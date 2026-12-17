"""Extract true 14x14 uniform patch pooling features & scores from CT-RATE processed_224_npy."""
import argparse
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from build_concept_cache import CT_RATE_CONCEPTS
from extract_biomedclip_features import SliceBagDataset, load_rows
from test_biomedclip_local_zeroshot import encode_patches_biomedclip


@torch.no_grad()
def extract_uniform_split(model, records, diff_q, device, batch_size=8):
    loader = DataLoader(SliceBagDataset(records), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    uni_feats, uni_scores = [], []
    for i, x in enumerate(loader):
        b, s, c, h, w = x.shape
        x = x.view(b * s, c, h, w).to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            p_emb = encode_patches_biomedclip(model, x).view(b, s * 196, -1)  # (B, 9408, 512)
        f_uni = F.normalize(p_emb.mean(dim=1), dim=-1)                        # (B, 512)
        s_uni = torch.einsum('btd,cd->btc', p_emb, diff_q).mean(dim=1)        # (B, 18)
        uni_feats.append(f_uni.half().cpu())
        uni_scores.append(s_uni.float().cpu())
        if (i + 1) % 50 == 0 or (i + 1) == len(loader):
            print(f'  Extracted uniform 14x14 patch features {min((i + 1) * batch_size, len(records))}/{len(records)}', flush=True)
    return torch.cat(uni_feats, dim=0), torch.cat(uni_scores, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--npz-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--train-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_train_3000.csv'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_uniform_patch_cache.pt'))
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ['HF_ENDPOINT'] = args.hf_endpoint

    import open_clip

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    model, _ = open_clip.create_model_from_pretrained(model_id)
    tokenizer = open_clip.get_tokenizer(model_id)
    model = model.to(device).eval()

    prompts = []
    for _, pos, neg in CT_RATE_CONCEPTS:
        prompts.extend([pos, neg])
    with torch.no_grad():
        tokens = tokenizer(prompts, context_length=256).to(device)
        txt_emb = F.normalize(model.encode_text(tokens).float(), dim=-1).view(len(CT_RATE_CONCEPTS), 2, -1)
        diff_q = txt_emb[:, 0] - txt_emb[:, 1]

    train_recs, _ = load_rows(args.train_csv, args.npy_dir, args.npz_dir, 'train')
    test_recs, _ = load_rows(args.test_csv, args.npy_dir, args.npz_dir, 'test')

    print(f'Extracting true 14x14 uniform patch pool for train ({len(train_recs)})...', flush=True)
    tr_uf, tr_us = extract_uniform_split(model, train_recs, diff_q, device, args.batch_size)
    print(f'Extracting true 14x14 uniform patch pool for test ({len(test_recs)})...', flush=True)
    te_uf, te_us = extract_uniform_split(model, test_recs, diff_q, device, args.batch_size)

    torch.save({
        'train_uniform_feats': tr_uf,
        'train_uniform_scores': tr_us,
        'test_uniform_feats': te_uf,
        'test_uniform_scores': te_us,
    }, args.out_path)
    mb = args.out_path.stat().st_size / (1024 * 1024)
    print(f'Saved {args.out_path} ({mb:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
