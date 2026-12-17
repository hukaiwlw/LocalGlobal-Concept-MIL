"""Extract and cache frozen BiomedCLIP global slice + 14x14 local-patch features for COVID-CT."""
import argparse
import csv
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from test_covid_ct_zeroshot import (
    NEG_PROMPT,
    POS_PROMPT,
    encode_patches_biomedclip,
    load_nifti_hu,
    preprocess_ct_slices,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT/COVID-CT'))
    parser.add_argument('--num-slices', type=int, default=32)
    parser.add_argument('--tau', type=float, default=0.05)
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT/covid_ct_biomedclip_cache.pt'))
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
        text_diff = F.normalize(diff_q, dim=-1).unsqueeze(0)  # (1, 512)

    gen = torch.Generator().manual_seed(74123)
    rand_pos_q = F.normalize(torch.randn(pos_q.shape, generator=gen), dim=-1).to(device)
    rand_neg_q = F.normalize(torch.randn(neg_q.shape, generator=gen), dim=-1).to(device)
    rand_diff_q = rand_pos_q - rand_neg_q
    rand_diff = F.normalize(rand_diff_q, dim=-1).unsqueeze(0)

    with (args.data_dir / 'labels/covid.csv').open('r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    glob_feats, loc_feats, loc_scores, rnd_feats, rnd_scores, labels, case_ids = [], [], [], [], [], [], []
    with torch.no_grad():
        for i, r in enumerate(rows, 1):
            p = args.data_dir / 'images' / r['case_id']
            if not p.exists():
                continue
            x = preprocess_ct_slices(load_nifti_hu(p), num_slices=args.num_slices).to(device)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                img_emb = F.normalize(model.encode_image(x).float(), dim=-1)    # (S, 512)
                p_emb = encode_patches_biomedclip(model, x).reshape(-1, 512)    # (S*196, 512)

            w_txt = F.softmax((p_emb @ pos_q) / args.tau, dim=0)                # (S*196,)
            lf = F.normalize(w_txt @ p_emb, dim=-1).unsqueeze(0)                # (1, 512)
            ls = (w_txt * (p_emb @ diff_q)).sum().unsqueeze(0)                  # (1,)

            w_rnd = F.softmax((p_emb @ rand_pos_q) / args.tau, dim=0)
            rf = F.normalize(w_rnd @ p_emb, dim=-1).unsqueeze(0)
            rs = (w_rnd * (p_emb @ rand_diff_q)).sum().unsqueeze(0)

            glob_feats.append(img_emb.half().cpu())
            loc_feats.append(lf.half().cpu())
            loc_scores.append(ls.float().cpu())
            rnd_feats.append(rf.half().cpu())
            rnd_scores.append(rs.float().cpu())
            labels.append(float(r['covid']))
            case_ids.append(r['case_id'])
            if i % 100 == 0 or i == len(rows):
                print(f'  Extracted {i}/{len(rows)} scans...', flush=True)

    torch.save(
        {
            'glob_feats': torch.stack(glob_feats),
            'loc_feats': torch.stack(loc_feats),
            'loc_scores': torch.stack(loc_scores),
            'rnd_feats': torch.stack(rnd_feats),
            'rnd_scores': torch.stack(rnd_scores),
            'labels': torch.tensor(labels, dtype=torch.float32).unsqueeze(-1),
            'text_diff': text_diff.cpu(),
            'rand_diff': rand_diff.cpu(),
            'case_ids': case_ids,
        },
        args.out_path,
    )
    mb = args.out_path.stat().st_size / (1024 * 1024)
    print(f'Saved {args.out_path} ({mb:.1f} MB) | N={len(labels)} pos={int(sum(labels))}', flush=True)


if __name__ == '__main__':
    main()
