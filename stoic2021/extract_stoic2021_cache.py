"""Extract frozen BiomedCLIP global + 14x14 local cache for STOIC2021 (prospective confirmation)."""
import argparse
import csv
import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/root/zhongshan/MIL/COVID-CT')
from test_covid_ct_zeroshot import (
    NEG_PROMPT,
    POS_PROMPT,
    encode_patches_biomedclip,
    load_nifti_hu,
    preprocess_ct_slices,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021'))
    parser.add_argument('--num-slices', type=int, default=32)
    parser.add_argument('--tau', type=float, default=0.05)
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021/stoic2021_biomedclip_cache.pt'))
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
        text_diff = diff_q.unsqueeze(0)  # (1, 512), unnormalized norm ~0.6

    gen = torch.Generator().manual_seed(74123)
    rand_pos_q = F.normalize(torch.randn(pos_q.shape, generator=gen), dim=-1).to(device)
    rand_neg_q = F.normalize(torch.randn(neg_q.shape, generator=gen), dim=-1).to(device)
    rand_diff_raw = rand_pos_q - rand_neg_q
    norm_ratio = diff_q.norm() / rand_diff_raw.norm().clamp_min(1e-6)
    rand_diff_matched = (rand_diff_raw * norm_ratio).unsqueeze(0)

    with (args.data_dir / 'selected_manifest.csv').open('r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    splits = {'train': {'g': [], 'lf': [], 'ls': [], 'rf': [], 'rs': [], 'y': [], 'id': []},
              'val': {'g': [], 'lf': [], 'ls': [], 'rf': [], 'rs': [], 'y': [], 'id': []}}

    with torch.no_grad():
        for i, r in enumerate(rows, 1):
            sp = r['split']
            cid = r['case_id'] if str(r['case_id']).endswith('.nii.gz') else f"{r['case_id']}.nii.gz"
            p = args.data_dir / 'stoic2021/images' / cid
            if not p.exists() or sp not in splits:
                continue
            x = preprocess_ct_slices(load_nifti_hu(p), num_slices=args.num_slices).to(device)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                img_emb = F.normalize(model.encode_image(x).float(), dim=-1)
                p_emb = encode_patches_biomedclip(model, x).reshape(-1, 512)

            w_txt = F.softmax((p_emb @ pos_q) / args.tau, dim=0)
            lf = F.normalize(w_txt @ p_emb, dim=-1).unsqueeze(0)
            ls = (w_txt * (p_emb @ diff_q)).sum().unsqueeze(0)

            w_rnd = F.softmax((p_emb @ rand_pos_q) / args.tau, dim=0)
            rf = F.normalize(w_rnd @ p_emb, dim=-1).unsqueeze(0)
            rs = ((w_rnd * (p_emb @ rand_diff_raw)).sum() * norm_ratio).unsqueeze(0)

            d = splits[sp]
            d['g'].append(img_emb.half().cpu())
            d['lf'].append(lf.half().cpu())
            d['ls'].append(ls.float().cpu())
            d['rf'].append(rf.half().cpu())
            d['rs'].append(rs.float().cpu())
            d['y'].append(float(r['covid']))
            d['id'].append(cid)
            if i % 100 == 0 or i == len(rows):
                print(f'  Extracted {i}/{len(rows)} scans...', flush=True)

    out = {
        'text_diff': text_diff.cpu(),
        'rand_diff_matched': rand_diff_matched.cpu(),
    }
    for sp in ('train', 'val'):
        d = splits[sp]
        out[sp] = {
            'glob_feats': torch.stack(d['g']),
            'loc_feats': torch.stack(d['lf']),
            'loc_scores': torch.stack(d['ls']),
            'rnd_feats': torch.stack(d['rf']),
            'rnd_scores': torch.stack(d['rs']),
            'labels': torch.tensor(d['y'], dtype=torch.float32).unsqueeze(-1),
            'case_ids': d['id'],
        }
    torch.save(out, args.out_path)
    mb = args.out_path.stat().st_size / (1024 * 1024)
    print(f'Saved {args.out_path} ({mb:.1f} MB) | train={len(splits["train"]["y"])} val={len(splits["val"]["y"])}', flush=True)


if __name__ == '__main__':
    main()
