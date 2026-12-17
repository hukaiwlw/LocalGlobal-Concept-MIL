"""STOIC2021 isolated local-branch ablation + per-run predictions + patient-level paired bootstrap 95% CIs.

Runs from stoic2021_biomedclip_cache.pt (no raw NIfTI files required), keeping real medical global_prior
fixed across global_only, local_random_matched, and local_real, and saves all per-run predictions.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, '/home/root/zhongshan/MIL/CT-RATE')
import run_ct_rate_causal_ablation as causal_mod
import eval_ct_rate_baselines_val_f1 as base_mod
from run_stoic2021_confirmation import stratified_fewshot_idx


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: np.ndarray = None):
    yt, yp = y_true.reshape(-1), y_prob.reshape(-1)
    auc = float(roc_auc_score(yt, yp))
    ap = float(average_precision_score(yt, yp))
    th = 0.5 if thresh is None else float(thresh[0])
    f1 = float(f1_score(yt, (yp >= th).astype(int), zero_division=0))
    return auc, ap, f1, [auc]


causal_mod.compute_metrics = compute_binary_metrics
base_mod.compute_metrics = compute_binary_metrics


def binary_paired_bootstrap_ci(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_aucs, d_aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        d_aucs.append(float(roc_auc_score(yt, prob_a[idx]) - roc_auc_score(yt, prob_b[idx])))
        d_aps.append(float(average_precision_score(yt, prob_a[idx]) - average_precision_score(yt, prob_b[idx])))
    return (
        float(np.mean(d_aucs)), float(np.percentile(d_aucs, 2.5)), float(np.percentile(d_aucs, 97.5)),
        float(np.mean(d_aps)), float(np.percentile(d_aps, 2.5)), float(np.percentile(d_aps, 97.5)),
    )


def run_baseline_with_probs(arm_key, tr_x, tr_y, va_x, va_y, te_x, te_y, text_diff, device, model_seed, epochs=60):
    base_mod.set_seed(model_seed)
    if arm_key in ('attn_mil', 'trans_mil', 'ds_mil'):
        model = base_mod.FrozenMILModel(arm_key, dim=tr_x.shape[-1], num_classes=1, prior_dirs=text_diff).to(device)
    elif arm_key == 'clip_adapter':
        model = base_mod.CLIPAdapterMIL(text_diff, dim=tr_x.shape[-1], num_classes=1).to(device)
    elif arm_key == 'tip_adapter':
        tr_bags = torch.nn.functional.normalize(tr_x.mean(dim=1), dim=-1)
        model = base_mod.TipAdapterFMIL(text_diff, tr_bags, tr_y, num_classes=1).to(device)
    else:
        raise ValueError(arm_key)

    pos = tr_y.sum(dim=0).clamp_min(1.0)
    neg = (tr_y.shape[0] - pos).clamp_min(1.0)
    pos_weight = (neg / pos).clamp(1.0, 15.0).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
        va_auc, _, _, _ = compute_binary_metrics(va_y_np, va_p)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_p = torch.sigmoid(model(va_x_d)).cpu().numpy()
        th = causal_mod.tune_val_thresholds(va_y_np, va_p)
        te_p = torch.sigmoid(model(te_x_d)).cpu().numpy()
    te_auc, te_ap, te_f1, _ = compute_binary_metrics(te_y_np, te_p, thresh=th)
    return {'test_auc': te_auc, 'test_mAP': te_ap, 'test_f1': te_f1, 'te_prob': te_p.reshape(-1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021/stoic2021_biomedclip_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021/reports/isolated_ci'))
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    c = torch.load(args.cache, map_location='cpu', weights_only=False)
    tr, te = c['train'], c['val']
    text_diff = c['text_diff'].float()

    tr_x, tr_lf, tr_ls, tr_rf, tr_rs, tr_y = (
        tr['glob_feats'].float(), tr['loc_feats'].float(), tr['loc_scores'].float(),
        tr['rnd_feats'].float(), tr['rnd_scores'].float(), tr['labels'].float(),
    )
    te_x, te_lf, te_ls, te_rf, te_rs, te_y = (
        te['glob_feats'].float(), te['loc_feats'].float(), te['loc_scores'].float(),
        te['rnd_feats'].float(), te['rnd_scores'].float(), te['labels'].float(),
    )
    te_y_np = te_y.squeeze(-1).numpy()
    tr_y_np = tr_y.squeeze(-1).numpy().astype(int)

    seeds = [1024, 2024, 3407, 4096, 5120]
    fracs = [0.05, 0.10, 0.20]
    arms = [
        'ABMIL', 'Transformer-MIL', 'DSMIL-inspired',
        'CLIP-Adapter', 'Tip-Adapter-F',
        'global_only', 'local_random_matched', 'local_real',
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    md_lines = [
        '# STOIC2021 隔离局部分支与逐 Run 患者级配对置信区间（Untouched Held-Out Val N=397）',
        '',
        '| 训练比例 (人数) | 方法 | 单模型 AUC (Mean±SD) | 单模型 mAP (Mean±SD) | 5次集成 AUC | 5次集成 mAP |',
        '|---|---|---:|---:|---:|---:|',
    ]

    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        summary[tag] = {a: [] for a in arms}
        per_run_probs = {a: [] for a in arms}
        n_ex = 0

        for s in seeds:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=s + 100)
            tr_pool, va_idx_np = next(sss.split(np.zeros(len(tr_y_np)), tr_y_np))
            va_idx = torch.tensor(sorted(va_idx_np), dtype=torch.long)
            tr_idx = stratified_fewshot_idx(tr_y_np, tr_pool, frac, seed=s)
            n_ex = len(tr_idx)

            for arm_lbl, arm_key in [
                ('ABMIL', 'attn_mil'), ('Transformer-MIL', 'trans_mil'), ('DSMIL-inspired', 'ds_mil'),
                ('CLIP-Adapter', 'clip_adapter'), ('Tip-Adapter-F', 'tip_adapter'),
            ]:
                r = run_baseline_with_probs(
                    arm_key, tr_x[tr_idx], tr_y[tr_idx], tr_x[va_idx], tr_y[va_idx],
                    te_x, te_y, text_diff, device, model_seed=s, epochs=args.epochs,
                )
                per_run_probs[arm_lbl].append(r.pop('te_prob'))
                summary[tag][arm_lbl].append(r)

            for arm_lbl, (lf_p, ls_p, lf_t, ls_t, u_ls, u_lr) in [
                ('global_only', (tr_lf, tr_ls, te_lf, te_ls, False, False)),
                ('local_random_matched', (tr_rf, tr_rs, te_rf, te_rs, True, True)),
                ('local_real', (tr_lf, tr_ls, te_lf, te_ls, True, True)),
            ]:
                r = causal_mod.train_eval_matched(
                    tr_x[tr_idx], lf_p[tr_idx], ls_p[tr_idx], tr_y[tr_idx],
                    tr_x[va_idx], lf_p[va_idx], ls_p[va_idx], tr_y[va_idx],
                    te_x, lf_t, ls_t, te_y, text_diff, device, model_seed=s,
                    use_local_score=u_ls, use_local_res=u_lr, epochs=args.epochs,
                )
                per_run_probs[arm_lbl].append(r.pop('te_prob').reshape(-1))
                summary[tag][arm_lbl].append(r)

        print(f'\n=== STOIC2021 Isolated Local {tag} ({n_ex} patients, 5 runs, FIXED real global prior) ===', flush=True)
        for arm in arms:
            rs = summary[tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            ens_p = np.mean(np.stack(per_run_probs[arm], axis=0), axis=0)
            ens_auc, ens_ap, _, _ = compute_binary_metrics(te_y_np, ens_p)
            print(
                f'  {arm:22s} | Single AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} '
                f'| mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} | Ens AUC={ens_auc:.4f} mAP={ens_ap:.4f}',
                flush=True,
            )
            md_lines.append(
                f'| {tag} ({n_ex}人) | {arm} | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{ens_auc:.4f} | {ens_ap:.4f} |'
            )

        ens_real = np.mean(np.stack(per_run_probs['local_real'], axis=0), axis=0)
        for cmp_arm in ('global_only', 'Tip-Adapter-F', 'local_random_matched', 'ABMIL'):
            ens_cmp = np.mean(np.stack(per_run_probs[cmp_arm], axis=0), axis=0)
            da, a_lo, a_hi, dp, p_lo, p_hi = binary_paired_bootstrap_ci(te_y_np, ens_real, ens_cmp)
            wins = sum(1 for r1, r2 in zip(summary[tag]['local_real'], summary[tag][cmp_arm]) if r1['test_auc'] > r2['test_auc'])
            print(
                f'    [Ens Paired CI] vs {cmp_arm:20s}: dAUC={da:+.4f} [{a_lo:+.4f}, {a_hi:+.4f}] '
                f'| dAP={dp:+.4f} [{p_lo:+.4f}, {p_hi:+.4f}] | run_wins={wins}/5',
                flush=True,
            )

        np.savez(
            args.out_dir / f'per_run_preds_{tag.replace("%", "pct")}.npz',
            y_true=te_y_np,
            case_ids=np.array(te['case_ids']),
            **{arm: np.stack(per_run_probs[arm], axis=0) for arm in arms},
        )

    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
