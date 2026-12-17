"""1-minute test of BiomedCLIP 14x14 spatial patch-to-concept Zero-Shot on CT-RATE."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from build_concept_cache import CT_RATE_CONCEPTS
from test_biomedclip_zeroshot import BiomedTestDataset
from train_ct_rate_mil import compute_metrics, load_manifest


def encode_patches_biomedclip(model, x: torch.Tensor):
    """Extract L2-normalized 512-d spatial patch embeddings (N, 196, 512) from BiomedCLIP ViT-B/16."""
    visual = model.visual
    if hasattr(visual, 'trunk'):
        feats = visual.trunk.forward_features(x)  # (N, 197, 768), already normed by trunk.norm
        patches = feats[:, 1:, :]  # (N, 196, 768)
        if hasattr(visual, 'head') and hasattr(visual.head, 'proj'):
            patches = visual.head.proj(patches)
        elif hasattr(visual, 'proj') and visual.proj is not None:
            patches = patches @ visual.proj
        return F.normalize(patches.float(), dim=-1)
    raise RuntimeError(f'Unsupported visual module structure: {type(visual)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--tau', type=float, default=0.05)
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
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
        neg_q = txt_emb[:, 1]
        diff_q = pos_q - neg_q

    test_recs, label_cols = load_manifest(args.test_csv, args.data_dir, args.npy_dir, 'test')
    loader = DataLoader(BiomedTestDataset(test_recs), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_y, sc_patch_mean, sc_patch_attn = [], [], []
    with torch.no_grad():
        for x, y in loader:
            b, s, c, h, w = x.shape
            x = x.view(b * s, c, h, w).to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                p_emb = encode_patches_biomedclip(model, x).view(b, s * 196, -1)  # (B, 9408, 512)
            # Patch-level pos/neg contrast and pos attention
            p_diff = torch.einsum('btd,cd->btc', p_emb, diff_q)  # (B, 9408, 18)
            p_pos = torch.einsum('btd,cd->btc', p_emb, pos_q)    # (B, 9408, 18)
            w_attn = F.softmax(p_pos / args.tau, dim=1)          # (B, 9408, 18)
            sc_patch_mean.append(p_diff.mean(dim=1).cpu().numpy())
            sc_patch_attn.append((w_attn * p_diff).sum(dim=1).cpu().numpy())
            all_y.append(y.numpy())

    y_np = np.concatenate(all_y, axis=0)
    for name, sc in [('Local-Patch Mean Zero-Shot', np.concatenate(sc_patch_mean, axis=0)),
                     ('Local-Patch Concept-Query Zero-Shot', np.concatenate(sc_patch_attn, axis=0))]:
        probs = 1.0 / (1.0 + np.exp(-sc * 20.0))
        m = compute_metrics(y_np, probs, label_cols)
        print(f'\n=== BiomedCLIP {name} (N={len(y_np)}) ===', flush=True)
        print(f'  test_macro_auc = {m["macro_auc"]:.4f} | test_mAP = {m["mean_ap"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
