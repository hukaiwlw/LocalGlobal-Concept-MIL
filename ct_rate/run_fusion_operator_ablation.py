"""Compare 4 multi-scale fusion operators on CT-RATE (2%=48, 5%=120, 3 subset seeds x 5 folds = 15 runs):
1. feature_concat_mlp  : Concat(global_bag, local_feat) -> MLP
2. late_prob_fusion    : Independent global + local models averaged in probability space
3. gated_logit_fusion  : Per-class learnable sigmoid gate between global and local logits
4. additive_logit_ours : Proposed additive logit fusion with zero-initialized residuals
"""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_ct_rate_causal_ablation import MatchedConceptMIL, compute_metrics, set_seed, tune_val_thresholds


class ConcatFusionMIL(nn.Module):
    def __init__(self, dim: int = 512, num_classes: int = 18):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Dropout(0.3), nn.Linear(dim * 2, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1)
        )

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        w = F.softmax(self.attn(slice_x).squeeze(-1), dim=1).unsqueeze(-1)
        bag = F.normalize((w * slice_x).sum(dim=1), dim=-1).unsqueeze(1).expand_as(local_feats)
        cat = torch.cat([bag, local_feats], dim=-1)  # (B, C, 1024)
        return self.mlp(cat).squeeze(-1)


class GatedLogitMIL(nn.Module):
    def __init__(self, prior_dirs: torch.Tensor, dim: int = 512, num_classes: int = 18):
        super().__init__()
        self.base = MatchedConceptMIL(prior_dirs=prior_dirs, dim=dim, num_classes=num_classes)
        self.gate = nn.Parameter(torch.zeros(num_classes))

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        _, (gp, lp, gr, lr) = self.base.forward_parts(slice_x, local_feats, local_scores)
        g = torch.sigmoid(self.gate).unsqueeze(0)
        return 2.0 * (g * (gp + gr) + (1.0 - g) * (lp + lr)) + self.base.prior_bias.unsqueeze(0)


class LocalOnlyMIL(nn.Module):
    def __init__(self, dim: int = 512, num_classes: int = 18):
        super().__init__()
        self.local_scale = nn.Parameter(torch.full((num_classes,), 15.0))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.local_w = nn.Parameter(torch.zeros(num_classes, dim))
        self.local_norm = nn.LayerNorm(dim)

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        return local_scores * self.local_scale.unsqueeze(0) + (self.local_norm(local_feats) * self.local_w.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)


class MeanLinearMIL(nn.Module):
    def __init__(self, dim: int = 512, num_classes: int = 18):
        super().__init__()
        self.head = nn.Linear(dim, num_classes)

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        bag = F.normalize(slice_x.mean(dim=1), dim=-1)
        return self.head(bag)


class MeanMLPMIL(nn.Module):
    def __init__(self, dim: int = 512, num_classes: int = 18):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
        )

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        bag = F.normalize(slice_x.mean(dim=1), dim=-1)
        return self.head(bag)


def fit_predict(model_fn, tr_x, tr_lf, tr_ls, tr_y, va_x, va_lf, va_ls, va_y, te_x, te_lf, te_ls, device, seed, epochs=60):
    set_seed(seed)
    model = model_fn().to(device)
    pos = tr_y.sum(dim=0).clamp_min(1.0)
    neg = (tr_y.shape[0] - pos).clamp_min(1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(neg / pos).clamp(1.0, 15.0).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_x_d, tr_lf_d, tr_ls_d, tr_y_d = tr_x.to(device), tr_lf.to(device), tr_ls.to(device), tr_y.to(device)
    va_x_d, va_lf_d, va_ls_d = va_x.to(device), va_lf.to(device), va_ls.to(device)
    te_x_d, te_lf_d, te_ls_d = te_x.to(device), te_lf.to(device), te_ls.to(device)
    va_y_np = va_y.numpy()

    best_auc, best_state = -1.0, None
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
        va_auc, _, _, _ = compute_metrics(va_y_np, va_p)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_p = torch.sigmoid(model(va_x_d, va_lf_d, va_ls_d)).cpu().numpy()
        te_p = torch.sigmoid(model(te_x_d, te_lf_d, te_ls_d)).cpu().numpy()
    return va_p, te_p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--global-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    parser.add_argument('--local-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_local_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/fusion_operator_ablation'))
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    g = torch.load(args.global_cache, map_location='cpu', weights_only=False)
    l = torch.load(args.local_cache, map_location='cpu', weights_only=False)

    tr_x_all, tr_y_all, tr_folds = g['train_feats'].float(), g['train_labels'].float(), g['train_folds']
    te_x, te_y = g['test_feats'].float(), g['test_labels'].float()
    text_diff = g['text_pos_neg'][:, 0] - g['text_pos_neg'][:, 1]
    tr_lf_all, tr_ls_all = l['train_local_feats'].float(), l['train_local_scores'].float()
    te_lf, te_ls = l['test_local_feats'].float(), l['test_local_scores'].float()
    te_y_np = te_y.numpy()

    arms = ['mean_linear', 'mean_mlp', 'feature_concat_mlp', 'late_prob_fusion', 'gated_logit_fusion', 'additive_logit_ours']
    subset_seeds = [1024, 2024, 3407]
    fracs = [0.02, 0.05]

    # Log exact trainable parameter counts from instantiated models
    from run_biomedclip_fewshot import FrozenMILModel
    from run_biomedclip_local_fewshot import CLIPAdapterMIL
    param_models = {
        'ABMIL': FrozenMILModel('attn_mil', 512, 18),
        'Transformer-MIL': FrozenMILModel('trans_mil', 512, 18),
        'DSMIL-inspired': FrozenMILModel('ds_mil', 512, 18),
        'CLIP-Adapter': CLIPAdapterMIL(text_diff, 512, 18),
        'Mean-Linear': MeanLinearMIL(512, 18),
        'Mean-MLP': MeanMLPMIL(512, 18),
        'ConcatFusionMIL': ConcatFusionMIL(512, 18),
        'GatedLogitMIL': GatedLogitMIL(text_diff, 512, 18),
        'Local-Global Concept MIL': MatchedConceptMIL(text_diff, 512, 18),
    }
    print('Exact trainable parameter counts:', flush=True)
    for k, pm in param_models.items():
        n_p = sum(p.numel() for p in pm.parameters() if p.requires_grad)
        print(f'  {k:26s}: {n_p:,}', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    md_lines = [
        '# CT-RATE 多尺度融合算子与线性探针对比（3 Subset Seeds × 5 Folds = 15 Runs）',
        '',
        '| 训练比例 | 方法 / 融合算子 | Test AUC | Test mAP | Val-Tuned F1 | Ours 胜率 |',
        '|---|---|---:|---:|---:|---:|',
    ]

    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        summary[tag] = {a: [] for a in arms}
        n_ex = 0
        for s_seed in subset_seeds:
            for fold in range(5):
                tr_mask = tr_folds != fold
                va_mask = tr_folds == fold
                rng = random.Random(s_seed + fold)
                full_idx = torch.where(tr_mask)[0].tolist()
                rng.shuffle(full_idx)
                tr_idx = torch.tensor(sorted(full_idx[:max(1, int(round(len(full_idx) * frac)))]), dtype=torch.long)
                va_idx = torch.where(va_mask)[0]
                n_ex = len(tr_idx)
                m_seed = 1024 + fold
                va_y_np = tr_y_all[va_idx].numpy()

                fn_map = {
                    'mean_linear': lambda: MeanLinearMIL(512, 18),
                    'mean_mlp': lambda: MeanMLPMIL(512, 18),
                    'feature_concat_mlp': lambda: ConcatFusionMIL(512, 18),
                    'gated_logit_fusion': lambda: GatedLogitMIL(text_diff, 512, 18),
                    'additive_logit_ours': lambda: MatchedConceptMIL(text_diff, 512, 18, use_local_score=True, use_local_res=True),
                }
                for arm, m_fn in fn_map.items():
                    va_p, te_p = fit_predict(
                        m_fn, tr_x_all[tr_idx], tr_lf_all[tr_idx], tr_ls_all[tr_idx], tr_y_all[tr_idx],
                        tr_x_all[va_idx], tr_lf_all[va_idx], tr_ls_all[va_idx], tr_y_all[va_idx],
                        te_x, te_lf, te_ls, device, seed=m_seed, epochs=args.epochs,
                    )
                    th = tune_val_thresholds(va_y_np, va_p)
                    auc, ap, f1, _ = compute_metrics(te_y_np, te_p, thresh=th)
                    summary[tag][arm].append({'test_auc': auc, 'test_mAP': ap, 'test_f1': f1})

                # Late probability fusion: independent global_only + local_only
                va_pg, te_pg = fit_predict(
                    lambda: MatchedConceptMIL(text_diff, 512, 18, use_local_score=False, use_local_res=False),
                    tr_x_all[tr_idx], tr_lf_all[tr_idx], tr_ls_all[tr_idx], tr_y_all[tr_idx],
                    tr_x_all[va_idx], tr_lf_all[va_idx], tr_ls_all[va_idx], tr_y_all[va_idx],
                    te_x, te_lf, te_ls, device, seed=m_seed, epochs=args.epochs,
                )
                va_pl, te_pl = fit_predict(
                    lambda: LocalOnlyMIL(512, 18),
                    tr_x_all[tr_idx], tr_lf_all[tr_idx], tr_ls_all[tr_idx], tr_y_all[tr_idx],
                    tr_x_all[va_idx], tr_lf_all[va_idx], tr_ls_all[va_idx], tr_y_all[va_idx],
                    te_x, te_lf, te_ls, device, seed=m_seed, epochs=args.epochs,
                )
                va_p = 0.5 * (va_pg + va_pl)
                te_p = 0.5 * (te_pg + te_pl)
                th = tune_val_thresholds(va_y_np, va_p)
                auc, ap, f1, _ = compute_metrics(te_y_np, te_p, thresh=th)
                summary[tag]['late_prob_fusion'].append({'test_auc': auc, 'test_mAP': ap, 'test_f1': f1})

        print(f'\n=== CT-RATE Fusion Operator Ablation {tag} ({n_ex} patients, 15 runs) ===', flush=True)
        for arm in arms:
            rs = summary[tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            f1s = [r['test_f1'] for r in rs]
            wins = sum(1 for r1, r2 in zip(summary[tag]['additive_logit_ours'], rs) if r1['test_auc'] > r2['test_auc']) if arm != 'additive_logit_ours' else 15
            w_str = f'{wins}/15' if arm != 'additive_logit_ours' else '--'
            print(f'  {arm:22s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} | mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} | F1={np.mean(f1s):.4f}+-{np.std(f1s, ddof=1):.4f} | wins={w_str}', flush=True)
            md_lines.append(
                f'| {tag} ({n_ex}人) | `{arm}` | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} | {w_str} |'
            )

    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
