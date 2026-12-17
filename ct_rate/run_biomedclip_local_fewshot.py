"""5-fold few-shot benchmark comparing Local+Global Concept MIL against MIL & VLM SOTAs.

Baselines:
- MIL SOTAs: attn_mil (ABMIL, ICML'18), trans_mil (NeurIPS'21), ds_mil (CVPR'21)
- VLM Adaptation SOTAs: clip_adapter (IJCV'24), tip_adapter (ECCV'22)
- Ablations: text_prior_fusion (global-only), random_local_mil (random-query control)
- Proposed: local_global_concept_mil (global slice + 14x14 local patch concept query)
"""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from run_biomedclip_fewshot import compute_metrics, set_seed, train_and_eval_one


class CLIPAdapterMIL(nn.Module):
    """CLIP-Adapter (Gao et al., IJCV 2024) adapted to frozen BiomedCLIP bag features."""

    def __init__(self, prior_dirs: torch.Tensor, dim: int = 512, num_classes: int = 18, ratio: float = 0.2):
        super().__init__()
        self.register_buffer('prior_dirs', prior_dirs.clone())
        self.ratio = ratio
        self.scale = nn.Parameter(torch.full((num_classes,), 20.0))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.adapter = nn.Sequential(
            nn.Linear(dim, dim // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, dim, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, slice_x: torch.Tensor):
        bag = F.normalize(slice_x.mean(dim=1), dim=-1)
        adapted = F.normalize(self.ratio * self.adapter(bag) + (1.0 - self.ratio) * bag, dim=-1)
        return (adapted @ self.prior_dirs.T) * self.scale.unsqueeze(0) + self.bias.unsqueeze(0)


class TipAdapterFMIL(nn.Module):
    """Tip-Adapter-F (Zhang et al., ECCV 2022) adapted to multi-label few-shot bags."""

    def __init__(self, prior_dirs: torch.Tensor, tr_bags: torch.Tensor, tr_y: torch.Tensor,
                 num_classes: int = 18, beta: float = 5.5):
        super().__init__()
        self.register_buffer('prior_dirs', prior_dirs.clone())
        self.beta = beta
        self.scale = nn.Parameter(torch.full((num_classes,), 20.0))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.alpha = nn.Parameter(torch.ones(num_classes))
        self.keys = nn.Parameter(tr_bags.clone())  # (N_tr, D)
        # Signed multi-label targets in {-1, +1} normalized by N_tr
        self.register_buffer('vals', (2.0 * tr_y - 1.0) / max(1.0, float(tr_bags.shape[0]) * 0.1))

    def forward(self, slice_x: torch.Tensor):
        bag = F.normalize(slice_x.mean(dim=1), dim=-1)
        prior_logits = (bag @ self.prior_dirs.T) * self.scale.unsqueeze(0) + self.bias.unsqueeze(0)
        keys_norm = F.normalize(self.keys, dim=-1)
        affinity = torch.exp(-self.beta * (1.0 - bag @ keys_norm.T).clamp_min(0.0))
        cache_logits = (affinity @ self.vals) * self.alpha.unsqueeze(0)
        return prior_logits + cache_logits


def train_eval_vlm_sota(kind: str, tr_x, tr_y, va_x, va_y, te_x, te_y, prior_dirs, device, model_seed, epochs=60):
    set_seed(model_seed)
    if kind == 'clip_adapter':
        model = CLIPAdapterMIL(prior_dirs, dim=tr_x.shape[-1], num_classes=tr_y.shape[-1]).to(device)
    elif kind == 'tip_adapter':
        tr_bags = F.normalize(tr_x.mean(dim=1), dim=-1)
        model = TipAdapterFMIL(prior_dirs, tr_bags, tr_y, num_classes=tr_y.shape[-1]).to(device)
    else:
        raise ValueError(kind)

    pos = tr_y.sum(dim=0).clamp_min(1.0)
    neg = (tr_y.shape[0] - pos).clamp_min(1.0)
    pos_weight = (neg / pos).clamp(1.0, 15.0).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_x_d, tr_y_d = tr_x.to(device), tr_y.to(device)
    va_x_d, te_x_d = va_x.to(device), te_x.to(device)
    va_y_np, te_y_np = va_y.numpy(), te_y.numpy()

    best_val_auc, best_state = -1.0, None
    bs = min(32, tr_x.shape[0])
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(tr_x.shape[0], device=device)
        for i in range(0, tr_x.shape[0], bs):
            idx = perm[i:i + bs]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tr_x_d[idx]), tr_y_d[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_p = torch.sigmoid(model(va_x_d)).cpu().numpy()
        va_auc, _, _ = compute_metrics(va_y_np, va_p)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_p = torch.sigmoid(model(te_x_d)).cpu().numpy()
    te_auc, te_ap, te_f1 = compute_metrics(te_y_np, te_p)
    return {'val_auc': best_val_auc, 'test_auc': te_auc, 'test_mAP': te_ap, 'test_f1': te_f1}


class LocalGlobalConceptMIL(nn.Module):
    """Fuses global slice prior + 14x14 local-patch concept prior + few-shot visual residual."""

    def __init__(self, dim: int = 512, num_classes: int = 18, prior_dirs: torch.Tensor = None):
        super().__init__()
        self.register_buffer('prior_dirs', prior_dirs.clone())
        self.global_scale = nn.Parameter(torch.full((num_classes,), 15.0))
        self.local_scale = nn.Parameter(torch.full((num_classes,), 15.0))
        self.prior_bias = nn.Parameter(torch.zeros(num_classes))

        self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.global_res = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
        )
        nn.init.zeros_(self.global_res[-1].weight)
        nn.init.zeros_(self.global_res[-1].bias)

        self.local_w = nn.Parameter(torch.zeros(num_classes, dim))
        self.local_norm = nn.LayerNorm(dim)

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        global_sim = torch.einsum('bsd,cd->bsc', slice_x, self.prior_dirs).mean(dim=1)
        prior_logits = (
            global_sim * self.global_scale.unsqueeze(0)
            + local_scores * self.local_scale.unsqueeze(0)
            + self.prior_bias.unsqueeze(0)
        )
        w = F.softmax(self.attn(slice_x).squeeze(-1), dim=1).unsqueeze(-1)
        bag = F.normalize((w * slice_x).sum(dim=1), dim=-1)
        g_res = self.global_res(bag)
        l_res = (self.local_norm(local_feats) * self.local_w.unsqueeze(0)).sum(dim=-1)
        return prior_logits + g_res + l_res


def train_eval_local(tr_x, tr_lf, tr_ls, tr_y, va_x, va_lf, va_ls, va_y, te_x, te_lf, te_ls, te_y,
                     prior_dirs, device, model_seed, epochs=60):
    set_seed(model_seed)
    model = LocalGlobalConceptMIL(dim=tr_x.shape[-1], num_classes=tr_y.shape[-1], prior_dirs=prior_dirs).to(device)

    pos = tr_y.sum(dim=0).clamp_min(1.0)
    neg = (tr_y.shape[0] - pos).clamp_min(1.0)
    pos_weight = (neg / pos).clamp(1.0, 15.0).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_x_d, tr_lf_d, tr_ls_d, tr_y_d = tr_x.to(device), tr_lf.to(device), tr_ls.to(device), tr_y.to(device)
    va_x_d, va_lf_d, va_ls_d = va_x.to(device), va_lf.to(device), va_ls.to(device)
    te_x_d, te_lf_d, te_ls_d = te_x.to(device), te_lf.to(device), te_ls.to(device)
    va_y_np, te_y_np = va_y.numpy(), te_y.numpy()

    best_val_auc, best_state = -1.0, None
    bs = min(32, tr_x.shape[0])
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(tr_x.shape[0], device=device)
        for i in range(0, tr_x.shape[0], bs):
            idx = perm[i:i + bs]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tr_x_d[idx], tr_lf_d[idx], tr_ls_d[idx]), tr_y_d[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_p = torch.sigmoid(model(va_x_d, va_lf_d, va_ls_d)).cpu().numpy()
        va_auc, _, _ = compute_metrics(va_y_np, va_p)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_p = torch.sigmoid(model(te_x_d, te_lf_d, te_ls_d)).cpu().numpy()
    te_auc, te_ap, te_f1 = compute_metrics(te_y_np, te_p)
    return {'val_auc': best_val_auc, 'test_auc': te_auc, 'test_mAP': te_ap, 'test_f1': te_f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--global-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    parser.add_argument('--local-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_local_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/biomedclip_local_fewshot'))
    parser.add_argument('--subset-seed', type=int, default=1024)
    parser.add_argument('--model-seed', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    g = torch.load(args.global_cache, map_location='cpu', weights_only=False)
    l = torch.load(args.local_cache, map_location='cpu', weights_only=False)

    tr_x_all, tr_y_all, tr_folds = g['train_feats'].float(), g['train_labels'].float(), g['train_folds']
    te_x, te_y = g['test_feats'].float(), g['test_labels'].float()
    text_diff = g['text_pos_neg'][:, 0] - g['text_pos_neg'][:, 1]

    gen2 = torch.Generator().manual_seed(74123)
    rp = F.normalize(torch.randn(text_diff.shape, generator=gen2), dim=-1)
    rn = F.normalize(torch.randn(text_diff.shape, generator=gen2), dim=-1)
    rand_diff = rp - rn

    tr_lf_all, tr_ls_all = l['train_local_feats'].float(), l['train_local_scores'].float()
    tr_rf_all, tr_rs_all = l['train_rand_feats'].float(), l['train_rand_scores'].float()
    te_lf, te_ls = l['test_local_feats'].float(), l['test_local_scores'].float()
    te_rf, te_rs = l['test_rand_feats'].float(), l['test_rand_scores'].float()

    fracs = [0.02, 0.05, 0.10, 0.20]
    arms = [
        'attn_mil', 'trans_mil', 'ds_mil',
        'clip_adapter', 'tip_adapter',
        'text_prior_fusion', 'random_local_mil', 'local_global_concept_mil',
    ]
    all_res = {}
    md_lines = [
        '# CT-RATE：多尺度概念查询 MIL 与 5 大 SOTA 基线五折对比',
        '',
        '| 训练比例 (人数) | 方法 | Test AUC (Mean±SD) | Test mAP (Mean±SD) | Test F1 (Mean±SD) |',
        '|---|---|---:|---:|---:|',
    ]

    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        all_res[tag] = {a: [] for a in arms}
        n_ex = 0
        for fold in range(5):
            tr_m = tr_folds != fold
            va_m = tr_folds == fold
            rng = random.Random(args.subset_seed + fold)
            tr_idx_full = torch.where(tr_m)[0].tolist()
            va_idx = torch.where(va_m)[0]
            rng.shuffle(tr_idx_full)
            n_ex = max(1, int(round(len(tr_idx_full) * frac)))
            tr_idx = torch.tensor(sorted(tr_idx_full[:n_ex]), dtype=torch.long)

            for arm in ['attn_mil', 'trans_mil', 'ds_mil', 'text_prior_fusion']:
                p_dirs = text_diff if arm == 'text_prior_fusion' else None
                res = train_and_eval_one(
                    arm, tr_x_all[tr_idx], tr_y_all[tr_idx], tr_x_all[va_idx], tr_y_all[va_idx],
                    te_x, te_y, p_dirs, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                )
                all_res[tag][arm].append(res)

            for vlm_arm in ['clip_adapter', 'tip_adapter']:
                all_res[tag][vlm_arm].append(train_eval_vlm_sota(
                    vlm_arm, tr_x_all[tr_idx], tr_y_all[tr_idx], tr_x_all[va_idx], tr_y_all[va_idx],
                    te_x, te_y, text_diff, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                ))

            all_res[tag]['random_local_mil'].append(train_eval_local(
                tr_x_all[tr_idx], tr_rf_all[tr_idx], tr_rs_all[tr_idx], tr_y_all[tr_idx],
                tr_x_all[va_idx], tr_rf_all[va_idx], tr_rs_all[va_idx], tr_y_all[va_idx],
                te_x, te_rf, te_rs, te_y, rand_diff, device, model_seed=args.model_seed + fold, epochs=args.epochs,
            ))
            all_res[tag]['local_global_concept_mil'].append(train_eval_local(
                tr_x_all[tr_idx], tr_lf_all[tr_idx], tr_ls_all[tr_idx], tr_y_all[tr_idx],
                tr_x_all[va_idx], tr_lf_all[va_idx], tr_ls_all[va_idx], tr_y_all[va_idx],
                te_x, te_lf, te_ls, te_y, text_diff, device, model_seed=args.model_seed + fold, epochs=args.epochs,
            ))

        print(f'\n=== {tag} ({n_ex} patients/fold, 5-fold Mean+-SD) ===', flush=True)
        for arm in arms:
            rs = all_res[tag][arm]
            aucs, aps, f1s = [r['test_auc'] for r in rs], [r['test_mAP'] for r in rs], [r['test_f1'] for r in rs]
            print(f'  {arm:25s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} | '
                  f'mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} | '
                  f'F1={np.mean(f1s):.4f}+-{np.std(f1s, ddof=1):.4f}', flush=True)
            md_lines.append(
                f'| {tag} ({n_ex}人) | `{arm}` | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} |'
            )

        ours = [r['test_auc'] for r in all_res[tag]['local_global_concept_mil']]
        for cmp_arm in ('attn_mil', 'trans_mil', 'ds_mil', 'clip_adapter', 'tip_adapter', 'text_prior_fusion', 'random_local_mil'):
            other = [r['test_auc'] for r in all_res[tag][cmp_arm]]
            _, pval = stats.ttest_rel(ours, other)
            diff = np.mean(np.array(ours) - np.array(other))
            print(f'    [Paired t-test] local_global_concept_mil - {cmp_arm:18s}: {diff:+.4f} (p={pval:.4f})', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'summary.json').write_text(json.dumps(all_res, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved summary to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
