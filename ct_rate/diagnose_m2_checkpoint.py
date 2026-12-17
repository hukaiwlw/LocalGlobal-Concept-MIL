"""Zero-training diagnostic for M2 (concept_cross_attn) checkpoints on validation set.

Measures:
1. Magnitude of global_logits vs 0.5 * per_concept_logits.
2. Validation AUC/mAP under: full M2, global-only (local masked), local-only, and shuffled queries.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_ct_rate_mil import (
    CTRateBagDataset,
    CTRateMIL,
    compute_metrics,
    load_manifest,
)


@torch.no_grad()
def run_diagnostic(ckpt_path: Path, val_loader, label_cols, queries, device):
    model = CTRateMIL(
        arm='concept_cross_attn',
        num_classes=len(label_cols),
        queries=queries,
        pos_weight=torch.ones(len(label_cols), device=device),
        report_align=True,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()

    # Fixed derangement permutation for shuffled-query diagnostic
    perm = torch.tensor([(i + 1) % len(label_cols) for i in range(len(label_cols))], device=device)

    all_y, all_full, all_glob, all_loc, all_shuf = [], [], [], [], []
    glob_mags, loc_mags = [], []

    for x, y, _ in val_loader:
        x = x.to(device, non_blocking=True)
        b, s, c, h, w = x.shape
        with torch.amp.autocast('cuda', dtype=torch.float16):
            out = model.backbone(pixel_values=x.view(b * s, c, h, w))
            cls_tok = F.normalize(out.last_hidden_state[:, 0].view(b, s, -1), dim=-1)
            attn_logits = model.slice_attn(cls_tok).squeeze(-1)
            attn_w = F.softmax(attn_logits, dim=1).unsqueeze(-1)
            bag_feat = F.normalize((attn_w * cls_tok).sum(dim=1), dim=-1)
            global_logits = model.classifier(bag_feat).float()

            patches = out.last_hidden_state[:, 1:].view(b, s, -1, out.last_hidden_state.shape[-1])
            _, evidence = model.local_concept(patches, return_evidence=True)
            local_inc = 0.5 * (
                (evidence * model.concept_cls_w.unsqueeze(0)).sum(dim=-1)
                + model.concept_cls_b.unsqueeze(0)
            ).float()

            # Shuffled queries: recompute attention with permuted queries
            orig_q = model.local_concept.queries.clone()
            model.local_concept.queries.copy_(orig_q[perm])
            _, evidence_shuf = model.local_concept(patches, return_evidence=True)
            model.local_concept.queries.copy_(orig_q)
            local_inc_shuf = 0.5 * (
                (evidence_shuf * model.concept_cls_w.unsqueeze(0)).sum(dim=-1)
                + model.concept_cls_b.unsqueeze(0)
            ).float()

        glob_mags.append(global_logits.abs().mean().item())
        loc_mags.append(local_inc.abs().mean().item())

        all_y.append(y.numpy())
        all_full.append(torch.sigmoid(global_logits + local_inc).cpu().numpy())
        all_glob.append(torch.sigmoid(global_logits).cpu().numpy())
        all_loc.append(torch.sigmoid(local_inc).cpu().numpy())
        all_shuf.append(torch.sigmoid(global_logits + local_inc_shuf).cpu().numpy())

    y_np = np.concatenate(all_y, axis=0)
    m_full = compute_metrics(y_np, np.concatenate(all_full, axis=0), label_cols)
    m_glob = compute_metrics(y_np, np.concatenate(all_glob, axis=0), label_cols)
    m_loc = compute_metrics(y_np, np.concatenate(all_loc, axis=0), label_cols)
    m_shuf = compute_metrics(y_np, np.concatenate(all_shuf, axis=0), label_cols)

    print(f'\n=== {ckpt_path.parent.parent.name}/{ckpt_path.parent.name} (best_ep={ckpt["epoch"]}) ===')
    print(f'  Mean |global_logits| = {np.mean(glob_mags):.4f} | Mean |0.5*local_inc| = {np.mean(loc_mags):.4f}')
    print(f'  Full M2        : val_auc={m_full["macro_auc"]:.4f} | val_mAP={m_full["mean_ap"]:.4f}')
    print(f'  Global-Only    : val_auc={m_glob["macro_auc"]:.4f} | val_mAP={m_glob["mean_ap"]:.4f} (delta={m_glob["macro_auc"]-m_full["macro_auc"]:+.4f})')
    print(f'  Local-Only     : val_auc={m_loc["macro_auc"]:.4f} | val_mAP={m_loc["mean_ap"]:.4f}')
    print(f'  Shuffled Query : val_auc={m_shuf["macro_auc"]:.4f} | val_mAP={m_shuf["mean_ap"]:.4f} (delta={m_shuf["macro_auc"]-m_full["macro_auc"]:+.4f})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--train-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_train_3000.csv'))
    parser.add_argument('--concept-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/concept_cache.pt'))
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    all_train_recs, label_cols = load_manifest(args.train_csv, args.data_dir, args.npy_dir, 'train')
    val_recs = [r for r in all_train_recs if r['fold'] == 0]
    val_ds = CTRateBagDataset(val_recs, num_slices=48, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    queries = torch.load(args.concept_cache, map_location='cpu', weights_only=False)['queries']

    ckpts = [
        Path('/home/root/zhongshan/MIL/CT-RATE/reports/fold0_frac_02/m2_cross_attn_report/best.pt'),
        Path('/home/root/zhongshan/MIL/CT-RATE/reports/fold0_frac_02_seed2024/m2_cross_attn_report/best.pt'),
        Path('/home/root/zhongshan/MIL/CT-RATE/reports/fold0_frac_02_seed3407/m2_cross_attn_report/best.pt'),
        Path('/home/root/zhongshan/MIL/CT-RATE/reports/fold0_frac_05/m2_cross_attn_report/best.pt'),
    ]
    for p in ckpts:
        if p.exists():
            run_diagnostic(p, val_loader, label_cols, queries, device)


if __name__ == '__main__':
    main()
