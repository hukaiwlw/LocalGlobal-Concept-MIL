"""1-minute Zero-Shot check of BiomedCLIP Global Slice vs 14x14 Local Patch Concept-Query on COVID-CT."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import struct
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

CLIP_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073), dtype=torch.float32).view(1, 3, 1, 1)
CLIP_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711), dtype=torch.float32).view(1, 3, 1, 1)

POS_PROMPT = 'Chest CT showing COVID-19 pneumonia with bilateral peripheral ground-glass opacities and pulmonary consolidation.'
NEG_PROMPT = 'Normal chest CT with clear lung parenchyma and no ground-glass opacities or consolidation.'


def load_nifti_hu(path: Path) -> np.ndarray:
    """Load 3D NIfTI volume (.nii.gz) into float32 HU array of shape (S, H, W) without nibabel."""
    dt_map = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}
    with gzip.open(path, 'rb') as f:
        hdr = f.read(348)
        dim = struct.unpack('<8h', hdr[40:56])
        dtype_code = struct.unpack('<h', hdr[70:72])[0]
        vox_offset = max(348, int(struct.unpack('<f', hdr[108:112])[0]))
        slope, inter = struct.unpack('<2f', hdr[112:120])
        f.seek(vox_offset)
        raw = f.read()
    shape = dim[1:dim[0] + 1]
    arr = np.frombuffer(raw, dtype=dt_map[dtype_code]).reshape(shape, order='F').astype(np.float32)
    if slope not in (0.0, 1.0):
        arr = arr * slope
    if inter != 0.0:
        arr = arr + inter
    # (H, W, S) -> (S, H, W), rotate 90 deg so axial orientation is upright
    arr = np.transpose(arr, (2, 0, 1))
    return arr


def preprocess_ct_slices(vol: np.ndarray, num_slices: int = 32, size: int = 224) -> torch.Tensor:
    s = vol.shape[0]
    lo, hi = (int(0.1 * s), max(int(0.1 * s) + 1, int(0.9 * s))) if s > 16 else (0, s)
    idx = np.linspace(lo, hi - 1, num_slices).astype(int)
    sub = vol[idx]
    # Standard lung window [-1000, 400] HU -> [0, 1]
    sub = np.clip((sub - (-1000.0)) / 1400.0, 0.0, 1.0)
    t = torch.from_numpy(sub).unsqueeze(1).repeat(1, 3, 1, 1)  # (S, 3, H, W)
    if t.shape[-2:] != (size, size):
        t = F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False)
    return (t - CLIP_MEAN) / CLIP_STD


def encode_patches_biomedclip(model, x: torch.Tensor):
    visual = model.visual
    if hasattr(visual, 'trunk'):
        feats = visual.trunk.forward_features(x)
        patches = feats[:, 1:, :]
        if hasattr(visual, 'head') and hasattr(visual.head, 'proj'):
            patches = visual.head.proj(patches)
        elif hasattr(visual, 'proj') and visual.proj is not None:
            patches = patches @ visual.proj
        return F.normalize(patches.float(), dim=-1)
    raise RuntimeError(f'Unsupported visual module structure: {type(visual)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT/COVID-CT'))
    parser.add_argument('--num-slices', type=int, default=32)
    parser.add_argument('--tau', type=float, default=0.05)
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--out-json', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT/zeroshot_metrics.json'))
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ['HF_ENDPOINT'] = args.hf_endpoint

    import open_clip

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    print(f'Loading {model_id} ...', flush=True)
    model, _ = open_clip.create_model_from_pretrained(model_id)
    tokenizer = open_clip.get_tokenizer(model_id)
    model = model.to(device).eval()

    with torch.no_grad():
        tokens = tokenizer([POS_PROMPT, NEG_PROMPT], context_length=256).to(device)
        txt = F.normalize(model.encode_text(tokens).float(), dim=-1)
        pos_q, neg_q = txt[0], txt[1]
        diff_q = pos_q - neg_q

    with (args.data_dir / 'labels/covid.csv').open('r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    records = []
    for r in rows:
        p = args.data_dir / 'images' / r['case_id']
        if p.exists():
            records.append((r['case_id'], int(float(r['covid'])), r['split'], p))
    print(f'Evaluating {len(records)}/{len(rows)} COVID-CT scans (Global vs 14x14 Local)...', flush=True)

    splits, y_all, sc_gmean, sc_pmean, sc_pattn = [], [], [], [], []
    with torch.no_grad():
        for i, (cid, lbl, sp, p) in enumerate(records, 1):
            x = preprocess_ct_slices(load_nifti_hu(p), num_slices=args.num_slices).to(device)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                img_emb = F.normalize(model.encode_image(x).float(), dim=-1)
                p_emb = encode_patches_biomedclip(model, x).reshape(-1, 512)

            sc_gmean.append(float((img_emb @ diff_q).mean().item()))
            p_diff = p_emb @ diff_q
            p_pos = p_emb @ pos_q
            w_attn = torch.softmax(p_pos / args.tau, dim=0)
            sc_pmean.append(float(p_diff.mean().item()))
            sc_pattn.append(float((w_attn * p_diff).sum().item()))
            y_all.append(lbl)
            splits.append(sp)
            if i % 100 == 0:
                print(f'  Processed {i}/{len(records)}...', flush=True)

    y_np = np.array(y_all)
    sp_np = np.array(splits)
    results = {}
    for subset_name, mask in [('val', sp_np == 'val'), ('all', np.ones(len(y_np), dtype=bool))]:
        ym = y_np[mask]
        print(f'\n=== COVID-CT BiomedCLIP Zero-Shot [{subset_name}] (N={len(ym)}, pos={int(ym.sum())}) ===', flush=True)
        results[subset_name] = {}
        for mname, arr in [
            ('global_slice_mean', np.array(sc_gmean)[mask]),
            ('local_patch_mean', np.array(sc_pmean)[mask]),
            ('local_patch_concept_query', np.array(sc_pattn)[mask]),
        ]:
            auc = float(roc_auc_score(ym, arr))
            ap = float(average_precision_score(ym, arr))
            results[subset_name][mname] = {'auc': auc, 'ap': ap}
            print(f'  {mname:28s} | AUC={auc:.4f} | AP={ap:.4f}', flush=True)

    args.out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
