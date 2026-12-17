"""5-fold stratified few-shot benchmark on COVID-CT against MIL & VLM SOTAs."""
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

sys.path.insert(0, '/home/root/zhongshan/MIL/CT-RATE')
import run_biomedclip_fewshot as base_fs
import run_biomedclip_local_fewshot as local_fs


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    yt, yp = y_true.reshape(-1), y_prob.reshape(-1)
    auc = float(roc_auc_score(yt, yp))
    ap = float(average_precision_score(yt, yp))
    f1 = float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))
    return auc, ap, f1


base_fs.compute_metrics = compute_binary_metrics
local_fs.compute_metrics = compute_binary_metrics


def stratified_fewshot_idx(y_arr: np.ndarray, idx_pool: np.ndarray, frac: float, seed: int):
    rng = random.Random(seed)
    pos_idx = [int(i) for i in idx_pool if y_arr[i] == 1]
    neg_idx = [int(i) for i in idx_pool if y_arr[i] == 0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos = max(2, int(round(len(pos_idx) * frac)))
    n_neg = max(2, int(round(len(neg_idx) * frac)))
    sel = sorted(pos_idx[:n_pos] + neg_idx[:n_neg])
    return torch.tensor(sel, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT/covid_ct_biomedclip_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT/reports/fewshot_sota'))
    parser.add_argument('--subset-seed', type=int, default=1024)
    parser.add_argument('--model-seed', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    c = torch.load(args.cache, map_location='cpu', weights_only=False)
    x_all = c['glob_feats'].float()
    lf_all, ls_all = c['loc_feats'].float(), c['loc_scores'].float()
    rf_all, rs_all = c['rnd_feats'].float(), c['rnd_scores'].float()
    y_all = c['labels'].float()
    text_diff = c['text_diff'].float()
    rand_diff = c['rand_diff'].float()

    y_np = y_all.squeeze(-1).numpy().astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.subset_seed)
    splits = list(skf.split(np.zeros(len(y_np)), y_np))

    fracs = [0.05, 0.10, 0.20, 0.50]
    arms = [
        'attn_mil', 'trans_mil', 'ds_mil',
        'clip_adapter', 'tip_adapter',
        'text_prior_fusion', 'random_local_mil', 'local_global_concept_mil',
    ]
    all_res = {}
    md_lines = [
        '# COVID-CT：多尺度概念查询 MIL 与 SOTA 基线五折对比',
        '',
        '| 训练比例 (人数) | 方法 | Test AUC (Mean±SD) | Test mAP (Mean±SD) | Test F1 (Mean±SD) |',
        '|---|---|---:|---:|---:|',
    ]

    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        all_res[tag] = {a: [] for a in arms}
        n_ex = 0
        for fold, (tr_full, te_idx_np) in enumerate(splits):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=args.subset_seed + 100 + fold)
            tr_sub_rel, va_rel = next(sss.split(np.zeros(len(tr_full)), y_np[tr_full]))
            tr_pool = tr_full[tr_sub_rel]
            va_idx = torch.tensor(sorted(tr_full[va_rel]), dtype=torch.long)
            te_idx = torch.tensor(te_idx_np, dtype=torch.long)

            tr_idx = stratified_fewshot_idx(y_np, tr_pool, frac, seed=args.subset_seed + fold)
            n_ex = len(tr_idx)

            for arm in ['attn_mil', 'trans_mil', 'ds_mil', 'text_prior_fusion']:
                p_dirs = text_diff if arm == 'text_prior_fusion' else None
                res = base_fs.train_and_eval_one(
                    arm, x_all[tr_idx], y_all[tr_idx], x_all[va_idx], y_all[va_idx],
                    x_all[te_idx], y_all[te_idx], p_dirs, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                )
                all_res[tag][arm].append(res)

            for arm in ['clip_adapter', 'tip_adapter']:
                res = local_fs.train_eval_vlm_sota(
                    arm, x_all[tr_idx], y_all[tr_idx], x_all[va_idx], y_all[va_idx],
                    x_all[te_idx], y_all[te_idx], text_diff, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                )
                all_res[tag][arm].append(res)

            all_res[tag]['random_local_mil'].append(
                local_fs.train_eval_local(
                    x_all[tr_idx], rf_all[tr_idx], rs_all[tr_idx], y_all[tr_idx],
                    x_all[va_idx], rf_all[va_idx], rs_all[va_idx], y_all[va_idx],
                    x_all[te_idx], rf_all[te_idx], rs_all[te_idx], y_all[te_idx],
                    rand_diff, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                )
            )
            all_res[tag]['local_global_concept_mil'].append(
                local_fs.train_eval_local(
                    x_all[tr_idx], lf_all[tr_idx], ls_all[tr_idx], y_all[tr_idx],
                    x_all[va_idx], lf_all[va_idx], ls_all[va_idx], y_all[va_idx],
                    x_all[te_idx], lf_all[te_idx], ls_all[te_idx], y_all[te_idx],
                    text_diff, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                )
            )

        print(f'\n=== COVID-CT {tag} ({n_ex} patients/fold, 5-fold Mean+-SD) ===', flush=True)
        for arm in arms:
            rs = all_res[tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            f1s = [r['test_f1'] for r in rs]
            print(
                f'  {arm:24s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} '
                f'| mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} '
                f'| F1={np.mean(f1s):.4f}+-{np.std(f1s, ddof=1):.4f}',
                flush=True,
            )
            md_lines.append(
                f'| {tag} ({n_ex}人) | `{arm}` | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} |'
            )

        ours_auc = [r['test_auc'] for r in all_res[tag]['local_global_concept_mil']]
        ours_ap = [r['test_mAP'] for r in all_res[tag]['local_global_concept_mil']]
        for cmp_arm in ['attn_mil', 'ds_mil', 'clip_adapter', 'tip_adapter', 'text_prior_fusion', 'random_local_mil']:
            other_auc = [r['test_auc'] for r in all_res[tag][cmp_arm]]
            other_ap = [r['test_mAP'] for r in all_res[tag][cmp_arm]]
            _, p_auc = stats.ttest_rel(ours_auc, other_auc)
            _, p_ap = stats.ttest_rel(ours_ap, other_ap)
            d_auc = np.mean(np.array(ours_auc) - np.array(other_auc))
            d_ap = np.mean(np.array(ours_ap) - np.array(other_ap))
            print(f'    [Paired t-test] vs {cmp_arm:18s}: dAUC={d_auc:+.4f}(p={p_auc:.4f}) | dAP={d_ap:+.4f}(p={p_ap:.4f})', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'summary.json').write_text(json.dumps(all_res, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved summary to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
