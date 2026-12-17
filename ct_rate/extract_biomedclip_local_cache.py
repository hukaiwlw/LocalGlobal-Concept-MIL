"""Extract and cache BiomedCLIP 14x14 local-patch concept-queried features & scores (plus random-query control)."""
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
def extract_local_split(model, records, pos_q, diff_q, rand_pos_q, rand_diff_q, device, batch_size=8, tau=0.05):
    loader = DataLoader(SliceBagDataset(records), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    loc_feats, loc_scores, rnd_feats, rnd_scores = [], [], [], []
    for i, x in enumerate(loader):
        b, s, c, h, w = x.shape
        x = x.view(b * s, c, h, w).to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            p_emb = encode_patches_biomedclip(model, x).view(b, s * 196, -1)  # (B, 9408, 512)

        w_txt = F.softmax(torch.einsum('btd,cd->btc', p_emb, pos_q) / tau, dim=1)  # (B, 9408, 18)
        f_txt = F.normalize(torch.einsum('btc,btd->bcd', w_txt, p_emb), dim=-1)
        s_txt = (w_txt * torch.einsum('btd,cd->btc', p_emb, diff_q)).sum(dim=1)

        w_rnd = F.softmax(torch.einsum('btd,cd->btc', p_emb, rand_pos_q) / tau, dim=1)
        f_rnd = F.normalize(torch.einsum('btc,btd->bcd', w_rnd, p_emb), dim=-1)
        s_rnd = (w_rnd * torch.einsum('btd,cd->btc', p_emb, rand_diff_q)).sum(dim=1)

        loc_feats.append(f_txt.half().cpu())
        loc_scores.append(s_txt.float().cpu())
        rnd_feats.append(f_rnd.half().cpu())
        rnd_scores.append(s_rnd.float().cpu())
        if (i + 1) % 50 == 0 or (i + 1) == len(loader):
            print(f'  Extracted local patch features {min((i + 1) * batch_size, len(records))}/{len(records)}', flush=True)

    return (
        torch.cat(loc_feats, dim=0),
        torch.cat(loc_scores, dim=0),
        torch.cat(rnd_feats, dim=0),
        torch.cat(rnd_scores, dim=0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--tau', type=float, default=0.05)
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--npz-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--train-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_train_3000.csv'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_local_cache.pt'))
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
        pos_q = txt_emb[:, 0]
        diff_q = txt_emb[:, 0] - txt_emb[:, 1]

    gen = torch.Generator().manual_seed(74123)
    rand_pos_q = F.normalize(torch.randn(pos_q.shape, generator=gen), dim=-1).to(device)
    rand_neg_q = F.normalize(torch.randn(pos_q.shape, generator=gen), dim=-1).to(device)
    rand_diff_q = rand_pos_q - rand_neg_q

    train_recs, _ = load_rows(args.train_csv, args.npy_dir, args.npz_dir, 'train')
    test_recs, _ = load_rows(args.test_csv, args.npy_dir, args.npz_dir, 'test')

    print(f'Extracting local patch concept features for train ({len(train_recs)})...', flush=True)
    tr_lf, tr_ls, tr_rf, tr_rs = extract_local_split(model, train_recs, pos_q, diff_q, rand_pos_q, rand_diff_q, device, args.batch_size, args.tau)
    print(f'Extracting local patch concept features for test ({len(test_recs)})...', flush=True)
    te_lf, te_ls, te_rf, te_rs = extract_local_split(model, test_recs, pos_q, diff_q, rand_pos_q, rand_diff_q, device, args.batch_size, args.tau)

    torch.save(
        {
            'train_local_feats': tr_lf,
            'train_local_scores': tr_ls,
            'train_rand_feats': tr_rf,
            'train_rand_scores': tr_rs,
            'test_local_feats': te_lf,
            'test_local_scores': te_ls,
            'test_rand_feats': te_rf,
            'test_rand_scores': te_rs,
        },
        args.out_path,
    )
    mb = args.out_path.stat().st_size / (1024 * 1024)
    print(f'Saved {args.out_path} ({mb:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
