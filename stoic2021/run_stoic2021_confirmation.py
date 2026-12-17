"""Frozen prospective confirmation on STOIC2021 (400 held-out val cases).

Zero-Shot pre-check + 5-seed few-shot comparison (5%, 10%, 20% of train) using the exact
frozen architecture, prompts, and hyperparameters from CT-RATE / COVID-CT.
"""
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, '/home/root/zhongshan/MIL/CT-RATE')
import run_ct_rate_causal_ablation as causal_mod
import eval_ct_rate_baselines_val_f1 as base_mod


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: np.ndarray = None):
    yt, yp = y_true.reshape(-1), y_prob.reshape(-1)
    auc = float(roc_auc_score(yt, yp))
    ap = float(average_precision_score(yt, yp))
    th = 0.5 if thresh is None else float(thresh[0])
    f1 = float(f1_score(yt, (yp >= th).astype(int), zero_division=0))
    return auc, ap, f1, [auc]


causal_mod.compute_metrics = compute_binary_metrics
base_mod.compute_metrics = compute_binary_metrics


def stratified_fewshot_idx(y_arr: np.ndarray, idx_pool: np.ndarray, frac: float, seed: int):
    rng = random.Random(seed)
    pos_idx = [int(i) for i in idx_pool if y_arr[i] == 1]
    neg_idx = [int(i) for i in idx_pool if y_arr[i] == 0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos = max(2, int(round(len(pos_idx) * frac)))
    n_neg = max(2, int(round(len(neg_idx) * frac)))
    return torch.tensor(sorted(pos_idx[:n_pos] + neg_idx[:n_neg]), dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021/stoic2021_biomedclip_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021/reports/prospective_confirmation'))
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    c = torch.load(args.cache, map_location='cpu', weights_only=False)
    tr, te = c['train'], c['val']  # official held-out val is our untouched test cohort
    text_diff = c['text_diff'].float()
    rand_diff = c['rand_diff_matched'].float()

    tr_x, tr_lf, tr_ls, tr_rf, tr_rs, tr_y = (
        tr['glob_feats'].float(), tr['loc_feats'].float(), tr['loc_scores'].float(),
        tr['rnd_feats'].float(), tr['rnd_scores'].float(), tr['labels'].float(),
    )
    te_x, te_lf, te_ls, te_rf, te_rs, te_y = (
        te['glob_feats'].float(), te['loc_feats'].float(), te['loc_scores'].float(),
        te['rnd_feats'].float(), te['rnd_scores'].float(), te['labels'].float(),
    )
    te_y_np = te_y.squeeze(-1).numpy()

    # 1. Frozen Zero-Shot Pre-Check on untouched STOIC2021 val cohort
    zs_glob = torch.einsum('bsd,cd->bsc', te_x, text_diff).mean(dim=1).squeeze(-1).numpy()
    zs_loc = te_ls.squeeze(-1).numpy()
    zs_glob_auc, zs_glob_ap = float(roc_auc_score(te_y_np, zs_glob)), float(average_precision_score(te_y_np, zs_glob))
    zs_loc_auc, zs_loc_ap = float(roc_auc_score(te_y_np, zs_loc)), float(average_precision_score(te_y_np, zs_loc))
    print(f'\n=== STOIC2021 Frozen Zero-Shot Pre-Check (Untouched Val N={len(te_y_np)}, pos={int(te_y_np.sum())}) ===', flush=True)
    print(f'  Global Slice Mean        | AUC={zs_glob_auc:.4f} | AP={zs_glob_ap:.4f}', flush=True)
    print(f'  Local 14x14 Concept-Query| AUC={zs_loc_auc:.4f} | AP={zs_loc_ap:.4f}', flush=True)

    # 2. Frozen Few-Shot Confirmation (5 seeds)
    seeds = [1024, 2024, 3407, 4096, 5120]
    fracs = [0.05, 0.10, 0.20]
    arms = [
        'ABMIL', 'Transformer-MIL', 'DSMIL-inspired',
        'CLIP-Adapter', 'Tip-Adapter-F',
        'global_only', 'norm_matched_random_query', 'local_global_full',
    ]
    tr_y_np = tr_y.squeeze(-1).numpy().astype(int)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'zero_shot': {
            'n': int(len(te_y_np)), 'pos': int(te_y_np.sum()),
            'global_auc': zs_glob_auc, 'global_ap': zs_glob_ap,
            'local_auc': zs_loc_auc, 'local_ap': zs_loc_ap,
        },
        'runs': {},
    }
    md_lines = [
        '# STOIC2021 冻结参数独立前瞻确认（Untouched Val Cohort）',
        '',
        f'- Zero-Shot Global Slice (N={len(te_y_np)}): `AUC={zs_glob_auc:.4f}`, `AP={zs_glob_ap:.4f}`',
        f'- Zero-Shot Local 14×14 Concept-Query (N={len(te_y_np)}): `AUC={zs_loc_auc:.4f}`, `AP={zs_loc_ap:.4f}`',
        '',
        '| 训练比例 (人数) | 方法 | Test AUC (Mean±SD) | Test mAP (Mean±SD) | Val-Tuned F1 (Mean±SD) |',
        '|---|---|---:|---:|---:|',
    ]

    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        summary['runs'][tag] = {a: [] for a in arms}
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
                r = base_mod.run_baseline_val_f1(
                    arm_key, tr_x[tr_idx], tr_y[tr_idx], tr_x[va_idx], tr_y[va_idx],
                    te_x, te_y, text_diff, device, model_seed=s, epochs=args.epochs,
                )
                summary['runs'][tag][arm_lbl].append({
                    'test_auc': r['test_auc'], 'test_mAP': r['test_mAP'], 'test_f1': r['test_f1_tuned'],
                })

            for arm_lbl, (lf_p, ls_p, lf_t, ls_t, pdir, u_ls, u_lr) in [
                ('global_only', (tr_lf, tr_ls, te_lf, te_ls, text_diff, False, False)),
                ('norm_matched_random_query', (tr_rf, tr_rs, te_rf, te_rs, rand_diff, True, True)),
                ('local_global_full', (tr_lf, tr_ls, te_lf, te_ls, text_diff, True, True)),
            ]:
                r = causal_mod.train_eval_matched(
                    tr_x[tr_idx], lf_p[tr_idx], ls_p[tr_idx], tr_y[tr_idx],
                    tr_x[va_idx], lf_p[va_idx], ls_p[va_idx], tr_y[va_idx],
                    te_x, lf_t, ls_t, te_y, pdir, device, model_seed=s,
                    use_local_score=u_ls, use_local_res=u_lr, epochs=args.epochs,
                )
                r.pop('te_prob')
                summary['runs'][tag][arm_lbl].append(r)

        print(f'\n=== STOIC2021 {tag} ({n_ex} patients, 5-seed Mean+-SD) ===', flush=True)
        for arm in arms:
            rs = summary['runs'][tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            f1s = [r['test_f1'] for r in rs]
            print(
                f'  {arm:26s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} '
                f'| mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} '
                f'| Val-F1={np.mean(f1s):.4f}+-{np.std(f1s, ddof=1):.4f}',
                flush=True,
            )
            md_lines.append(
                f'| {tag} ({n_ex}人) | {arm} | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} |'
            )

        for cmp_arm in ('ABMIL', 'DSMIL-inspired', 'CLIP-Adapter', 'Tip-Adapter-F', 'global_only', 'norm_matched_random_query'):
            wins = sum(
                1 for r1, r2 in zip(summary['runs'][tag]['local_global_full'], summary['runs'][tag][cmp_arm])
                if r1['test_auc'] > r2['test_auc']
            )
            d_auc = np.mean([r1['test_auc'] - r2['test_auc'] for r1, r2 in zip(summary['runs'][tag]['local_global_full'], summary['runs'][tag][cmp_arm])])
            print(f'    [Paired] vs {cmp_arm:26s}: dAUC={d_auc:+.4f} | wins={wins}/5', flush=True)

    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
