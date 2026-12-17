"""1-minute Zero-Shot BiomedCLIP check on CT-RATE held-out test set (1,304 patients).

Tests whether BiomedCLIP's pre-aligned image-text space understands our 3-window
224x224 CT slices BEFORE investing any training compute.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from build_concept_cache import CT_RATE_CONCEPTS
from train_ct_rate_mil import compute_metrics, load_manifest

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class BiomedTestDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        arr = np.load(rec['path']) if rec['path'].endswith('.npy') else np.load(rec['path'])['slices']
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        return x, torch.from_numpy(rec['labels'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--proxy', type=str, default='http://127.0.0.1:7891')
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--local-dir', type=Path, default=None, help='Local BiomedCLIP dir (e.g. downloaded via ModelScope)')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
    parser.add_argument('--out-json', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/biomedclip_zeroshot/metrics.json'))
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ['HF_ENDPOINT'] = args.hf_endpoint
    if args.proxy and not args.hf_endpoint:
        os.environ['HTTP_PROXY'] = args.proxy
        os.environ['HTTPS_PROXY'] = args.proxy
    token = (os.environ.get('hf_API_KEY') or os.environ.get('HF_TOKEN') or '').strip()
    if token:
        os.environ['HF_TOKEN'] = token

    try:
        import open_clip
    except ImportError as e:
        raise SystemExit('Please install open_clip_torch first: pip install open_clip_torch') from e

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    if args.local_dir is not None and args.local_dir.exists():
        print(f'Loading BiomedCLIP from local dir: {args.local_dir} ...', flush=True)
        cfg = json.loads((args.local_dir / 'open_clip_config.json').read_text(encoding='utf-8'))
        model_cfg = cfg['model_cfg']
        model_name = 'biomedclip_local'
        open_clip.factory._MODEL_CONFIGS[model_name] = model_cfg
        ckpt_file = args.local_dir / 'open_clip_pytorch_model.bin'
        if not ckpt_file.exists():
            ckpt_file = args.local_dir / 'pytorch_model.bin'
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=str(ckpt_file))
        tokenizer = open_clip.get_tokenizer(model_name)
    else:
        print(f'Loading {model_id} (HF_ENDPOINT={os.environ.get("HF_ENDPOINT", "default")}) ...', flush=True)
        model, _ = open_clip.create_model_from_pretrained(model_id)
        tokenizer = open_clip.get_tokenizer(model_id)
    model = model.to(device).eval()

    prompts = []
    for _, pos, neg in CT_RATE_CONCEPTS:
        prompts.extend([pos, neg])

    with torch.no_grad():
        tokens = tokenizer(prompts, context_length=256).to(device)
        txt_emb = F.normalize(model.encode_text(tokens).float(), dim=-1)  # (36, D)
        txt_pairs = txt_emb.view(len(CT_RATE_CONCEPTS), 2, -1)
        pos_q = txt_pairs[:, 0]  # (18, D)
        neg_q = txt_pairs[:, 1]  # (18, D)
        diff_q = pos_q - neg_q   # (18, D)

    test_recs, label_cols = load_manifest(args.test_csv, args.data_dir, args.npy_dir, 'test')
    loader = DataLoader(BiomedTestDataset(test_recs), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_y, scores_mean, scores_top4 = [], [], []
    with torch.no_grad():
        for x, y in loader:
            b, s, c, h, w = x.shape
            x = x.view(b * s, c, h, w).to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                img_emb = F.normalize(model.encode_image(x).float(), dim=-1).view(b, s, -1)  # (B, S, D)
            slice_scores = torch.einsum('bsd,cd->bsc', img_emb, diff_q)  # (B, S, 18)
            scores_mean.append(slice_scores.mean(dim=1).cpu().numpy())
            top4, _ = torch.topk(slice_scores, k=4, dim=1)
            scores_top4.append(top4.mean(dim=1).cpu().numpy())
            all_y.append(y.numpy())

    y_np = np.concatenate(all_y, axis=0)
    results = {'model_id': model_id, 'num_patients': int(len(y_np))}
    for key, name, sc in [('mean_slice', 'Mean-Slice Zero-Shot', np.concatenate(scores_mean, axis=0)),
                          ('top4_slice', 'Top4-Slice Zero-Shot', np.concatenate(scores_top4, axis=0))]:
        # Sigmoid-rescaled pseudo-probs for metric helper (AUC/AP are scale-invariant)
        probs = 1.0 / (1.0 + np.exp(-sc * 20.0))
        m = compute_metrics(y_np, probs, label_cols)
        results[key] = m
        print(f'\n=== BiomedCLIP {name} (N={len(y_np)}) ===', flush=True)
        print(f'  test_macro_auc = {m["macro_auc"]:.4f} | test_mAP = {m["mean_ap"]:.4f}', flush=True)
        for k, v in m['per_class'].items():
            print(f'    {k:36s}: AUC={v["auc"]:.4f}  AP={v["ap"]:.4f}', flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved results to {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
