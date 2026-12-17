"""Strict P1+P2 causal ablation on CT-RATE (2%=48, 5%=120 patients).

Tests 7 matched arms under the exact same architecture, optimizer, and norm-matched priors:
1. global_only               : global prior + global visual residual (no local branch)
2. global_plus_local_score   : global + 14x14 local concept score (no trainable local_w)
3. global_plus_local_res     : global + trainable local_w residual (no local_score)
4. local_global_full         : full local + global concept MIL
5. norm_matched_random_query : same arch with random pos-neg vectors rescaled per-class to match text_diff norm
6. shuffled_medical_query    : same arch with the 18 medical concepts deranged across classes
7. no_local_attn_pool        : same arch & params, replacing 14x14 concept-queried features with global mean bag feat

Also logs 4-branch logit magnitudes, val-tuned F1 thresholds, 3 subset seeds x 5 folds (15 runs),
and patient-level paired bootstrap 95% CIs on the 1304 test patients.
"""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: np.ndarray = None):
    aucs, aps, f1s = [], [], []
    for c in range(y_true.shape[1]):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        if yt.sum() > 0 and (1 - yt).sum() > 0:
            aucs.append(roc_auc_score(yt, yp))
            aps.append(average_precision_score(yt, yp))
        th = 0.5 if thresh is None else float(thresh[c])
        f1s.append(f1_score(yt, (yp >= th).astype(int), zero_division=0))
    return float(np.mean(aucs)), float(np.mean(aps)), float(np.mean(f1s)), aucs


def tune_val_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.15, 0.85, 15)
    th = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    for c in range(y_true.shape[1]):
        yt, yp = y_true[:, c], y_prob[:, c]
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            f1 = f1_score(yt, (yp >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        th[c] = best_t
    return th


class MatchedConceptMIL(nn.Module):
    def __init__(self, prior_dirs: torch.Tensor, dim: int = 512, num_classes: int = 18,
                 use_local_score: bool = True, use_local_res: bool = True):
        super().__init__()
        self.register_buffer('prior_dirs', prior_dirs.clone())
        self.use_local_score = use_local_score
        self.use_local_res = use_local_res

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

    def forward_parts(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        global_sim = torch.einsum('bsd,cd->bsc', slice_x, self.prior_dirs).mean(dim=1)
        g_prior = global_sim * self.global_scale.unsqueeze(0)
        l_prior = local_scores * self.local_scale.unsqueeze(0) if self.use_local_score else torch.zeros_like(g_prior)

        w = F.softmax(self.attn(slice_x).squeeze(-1), dim=1).unsqueeze(-1)
        bag = F.normalize((w * slice_x).sum(dim=1), dim=-1)
        g_res = self.global_res(bag)
        l_res = (
            (self.local_norm(local_feats) * self.local_w.unsqueeze(0)).sum(dim=-1)
            if self.use_local_res else torch.zeros_like(g_prior)
        )
        logits = g_prior + l_prior + g_res + l_res + self.prior_bias.unsqueeze(0)
        return logits, (g_prior, l_prior, g_res, l_res)

    def forward(self, slice_x: torch.Tensor, local_feats: torch.Tensor, local_scores: torch.Tensor):
        logits, _ = self.forward_parts(slice_x, local_feats, local_scores)
        return logits


def train_eval_matched(tr_x, tr_lf, tr_ls, tr_y, va_x, va_lf, va_ls, va_y, te_x, te_lf, te_ls, te_y,
                       prior_dirs, device, model_seed, use_local_score=True, use_local_res=True, epochs=60):
    set_seed(model_seed)
    model = MatchedConceptMIL(
        prior_dirs=prior_dirs, dim=tr_x.shape[-1], num_classes=tr_y.shape[-1],
        use_local_score=use_local_score, use_local_res=use_local_res,
    ).to(device)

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
        va_auc, _, _, _ = compute_metrics(va_y_np, va_p)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_p = torch.sigmoid(model(va_x_d, va_lf_d, va_ls_d)).cpu().numpy()
        th = tune_val_thresholds(va_y_np, va_p)
        te_logits, parts = model.forward_parts(te_x_d, te_lf_d, te_ls_d)
        te_p = torch.sigmoid(te_logits).cpu().numpy()
        mags = [float(p.abs().mean().item()) for p in parts]

    te_auc, te_ap, te_f1, per_cls_auc = compute_metrics(te_y_np, te_p, thresh=th)
    return {
        'val_auc': best_val_auc,
        'test_auc': te_auc,
        'test_mAP': te_ap,
        'test_f1': te_f1,
        'per_cls_auc': per_cls_auc,
        'logit_mags': {'g_prior': mags[0], 'l_prior': mags[1], 'g_res': mags[2], 'l_res': mags[3]},
        'te_prob': te_p,
    }


def paired_bootstrap_ci(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    d_aucs, d_aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa, pb = prob_a[idx], prob_b[idx]
        aucs_a, aps_a, aucs_b, aps_b = [], [], [], []
        for c in range(yt.shape[1]):
            if yt[:, c].sum() > 0 and (1 - yt[:, c]).sum() > 0:
                aucs_a.append(roc_auc_score(yt[:, c], pa[:, c]))
                aucs_b.append(roc_auc_score(yt[:, c], pb[:, c]))
                aps_a.append(average_precision_score(yt[:, c], pa[:, c]))
                aps_b.append(average_precision_score(yt[:, c], pb[:, c]))
        d_aucs.append(float(np.mean(aucs_a) - np.mean(aucs_b)))
        d_aps.append(float(np.mean(aps_a) - np.mean(aps_b)))
    return (
        float(np.mean(d_aucs)), float(np.percentile(d_aucs, 2.5)), float(np.percentile(d_aucs, 97.5)),
        float(np.mean(d_aps)), float(np.percentile(d_aps, 2.5)), float(np.percentile(d_aps, 97.5)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--global-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    parser.add_argument('--local-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_local_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/causal_ablation'))
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    g = torch.load(args.global_cache, map_location='cpu', weights_only=False)
    l = torch.load(args.local_cache, map_location='cpu', weights_only=False)

    tr_x_all, tr_y_all, tr_folds = g['train_feats'].float(), g['train_labels'].float(), g['train_folds']
    te_x, te_y = g['test_feats'].float(), g['test_labels'].float()
    text_diff = g['text_pos_neg'][:, 0] - g['text_pos_neg'][:, 1]  # (18, 512)

    # Reconstruct raw random pos-neg and rescale per-class to EXACTLY match text_diff norms
    gen2 = torch.Generator().manual_seed(74123)
    rp = F.normalize(torch.randn(text_diff.shape, generator=gen2), dim=-1)
    rn = F.normalize(torch.randn(text_diff.shape, generator=gen2), dim=-1)
    rand_diff_raw = rp - rn
    text_norms = text_diff.norm(dim=-1, keepdim=True)               # (18, 1)
    rand_norms = rand_diff_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    norm_ratio = text_norms / rand_norms                            # (18, 1)
    rand_diff_matched = rand_diff_raw * norm_ratio

    tr_lf_all, tr_ls_all = l['train_local_feats'].float(), l['train_local_scores'].float()
    tr_rf_all, tr_rs_all = l['train_rand_feats'].float(), l['train_rand_scores'].float() * norm_ratio.view(1, -1)
    te_lf, te_ls = l['test_local_feats'].float(), l['test_local_scores'].float()
    te_rf, te_rs = l['test_rand_feats'].float(), l['test_rand_scores'].float() * norm_ratio.view(1, -1)

    print(f'Norm check | text_diff min/max={text_norms.min():.3f}/{text_norms.max():.3f} '
          f'| rand_raw={rand_norms.min():.3f}/{rand_norms.max():.3f} '
          f'| rand_matched={rand_diff_matched.norm(dim=-1).min():.3f}/{rand_diff_matched.norm(dim=-1).max():.3f}', flush=True)

    # Derangement permutation for shuffled_medical_query
    shuf_perm = torch.tensor([(c + 5) % 18 for c in range(18)], dtype=torch.long)
    text_diff_shuf = text_diff[shuf_perm]
    tr_lf_shuf, tr_ls_shuf = tr_lf_all[:, shuf_perm, :], tr_ls_all[:, shuf_perm]
    te_lf_shuf, te_ls_shuf = te_lf[:, shuf_perm, :], te_ls[:, shuf_perm]

    # Uniform bag-mean pooling baseline (same params, no 14x14 concept attention)
    tr_bag_mean = F.normalize(tr_x_all.mean(dim=1), dim=-1)
    te_bag_mean = F.normalize(te_x.mean(dim=1), dim=-1)
    tr_uf_all = tr_bag_mean.unsqueeze(1).expand(-1, 18, -1)
    te_uf = te_bag_mean.unsqueeze(1).expand(-1, 18, -1)
    tr_us_all = torch.einsum('bsd,cd->bsc', tr_x_all, text_diff).mean(dim=1)
    te_us = torch.einsum('bsd,cd->bsc', te_x, text_diff).mean(dim=1)

    arms = [
        'global_only',
        'global_plus_local_score',
        'global_plus_local_res',
        'local_global_full',
        'norm_matched_random_query',
        'shuffled_medical_query',
        'no_local_attn_pool',
    ]
    subset_seeds = [1024, 2024, 3407]
    fracs = [0.02, 0.05]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    md_lines = [
        '# CT-RATE P1+P2 严格同架构/同范数因果消融（3 Subset Seeds × 5 Folds = 15 Runs）',
        '',
        '| 训练比例 | 方法 | Test AUC | Test mAP | Val-Tuned F1 | \\|g_prior\\| | \\|l_prior\\| | \\|g_res\\| | \\|l_res\\| |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]

    te_y_np = te_y.numpy()
    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        summary[tag] = {a: [] for a in arms}
        ens_probs = {a: np.zeros_like(te_y_np) for a in arms}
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
                cfg_map = {
                    'global_only': (tr_lf_all, tr_ls_all, te_lf, te_ls, text_diff, False, False),
                    'global_plus_local_score': (tr_lf_all, tr_ls_all, te_lf, te_ls, text_diff, True, False),
                    'global_plus_local_res': (tr_lf_all, tr_ls_all, te_lf, te_ls, text_diff, False, True),
                    'local_global_full': (tr_lf_all, tr_ls_all, te_lf, te_ls, text_diff, True, True),
                    'norm_matched_random_query': (tr_rf_all, tr_rs_all, te_rf, te_rs, rand_diff_matched, True, True),
                    'shuffled_medical_query': (tr_lf_shuf, tr_ls_shuf, te_lf_shuf, te_ls_shuf, text_diff_shuf, True, True),
                    'no_local_attn_pool': (tr_uf_all, tr_us_all, te_uf, te_us, text_diff, True, True),
                }
                for arm in arms:
                    lf_pool, ls_pool, lf_te, ls_te, pdir, u_ls, u_lr = cfg_map[arm]
                    r = train_eval_matched(
                        tr_x_all[tr_idx], lf_pool[tr_idx], ls_pool[tr_idx], tr_y_all[tr_idx],
                        tr_x_all[va_idx], lf_pool[va_idx], ls_pool[va_idx], tr_y_all[va_idx],
                        te_x, lf_te, ls_te, te_y, pdir, device, model_seed=m_seed,
                        use_local_score=u_ls, use_local_res=u_lr, epochs=args.epochs,
                    )
                    ens_probs[arm] += r.pop('te_prob') / (len(subset_seeds) * 5)
                    summary[tag][arm].append(r)

        print(f'\n=== CT-RATE {tag} ({n_ex} patients, 15 paired runs: 3 subset seeds x 5 folds) ===', flush=True)
        for arm in arms:
            rs = summary[tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            f1s = [r['test_f1'] for r in rs]
            gp = np.mean([r['logit_mags']['g_prior'] for r in rs])
            lp = np.mean([r['logit_mags']['l_prior'] for r in rs])
            gr = np.mean([r['logit_mags']['g_res'] for r in rs])
            lr = np.mean([r['logit_mags']['l_res'] for r in rs])
            print(
                f'  {arm:26s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} '
                f'| mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} '
                f'| F1={np.mean(f1s):.4f}+-{np.std(f1s, ddof=1):.4f} '
                f'| |gp|={gp:.2f} |lp|={lp:.2f} |gr|={gr:.2f} |lr|={lr:.2f}',
                flush=True,
            )
            md_lines.append(
                f'| {tag} ({n_ex}人) | `{arm}` | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} | '
                f'{gp:.2f} | {lp:.2f} | {gr:.2f} | {lr:.2f} |'
            )

        print(f'  --- Patient-Level Paired Bootstrap 95% CI (N=1304, ensemble of 15 runs): local_global_full vs comparators ---', flush=True)
        for cmp_arm in [a for a in arms if a != 'local_global_full']:
            da, a_lo, a_hi, dp, p_lo, p_hi = paired_bootstrap_ci(te_y_np, ens_probs['local_global_full'], ens_probs[cmp_arm])
            wins = sum(
                1 for r1, r2 in zip(summary[tag]['local_global_full'], summary[tag][cmp_arm])
                if r1['test_auc'] > r2['test_auc']
            )
            print(
                f'    vs {cmp_arm:26s}: dAUC={da:+.4f} [{a_lo:+.4f}, {a_hi:+.4f}] '
                f'| dmAP={dp:+.4f} [{p_lo:+.4f}, {p_hi:+.4f}] | run_wins={wins}/15',
                flush=True,
            )
        np.savez(args.out_dir / f'patient_preds_{tag.replace("%", "pct")}.npz', y_true=te_y_np, **ens_probs)

    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved causal ablation report to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
