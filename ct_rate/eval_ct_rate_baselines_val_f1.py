"""Evaluate SOTA baselines on CT-RATE (2%=48, 5%=120) with val-tuned F1 thresholds (3 subset seeds x 5 folds)."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from run_biomedclip_fewshot import FrozenMILModel
from run_biomedclip_local_fewshot import CLIPAdapterMIL, TipAdapterFMIL
from run_ct_rate_causal_ablation import compute_metrics, set_seed, train_eval_matched, tune_val_thresholds


def run_baseline_val_f1(arm: str, tr_x, tr_y, va_x, va_y, te_x, te_y, prior_dirs, device, model_seed, epochs=60):
    set_seed(model_seed)
    if arm in ('attn_mil', 'trans_mil', 'ds_mil'):
        model = FrozenMILModel(arm, dim=tr_x.shape[-1], num_classes=tr_y.shape[-1], prior_dirs=prior_dirs).to(device)
    elif arm == 'clip_adapter':
        model = CLIPAdapterMIL(prior_dirs, dim=tr_x.shape[-1], num_classes=tr_y.shape[-1]).to(device)
    elif arm == 'tip_adapter':
        tr_bags = torch.nn.functional.normalize(tr_x.mean(dim=1), dim=-1)
        model = TipAdapterFMIL(prior_dirs, tr_bags, tr_y, num_classes=tr_y.shape[-1]).to(device)
    else:
        raise ValueError(arm)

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
        va_auc, _, _, _ = compute_metrics(va_y_np, va_p)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_p = torch.sigmoid(model(va_x_d)).cpu().numpy()
        th = tune_val_thresholds(va_y_np, va_p)
        te_p = torch.sigmoid(model(te_x_d)).cpu().numpy()

    te_auc, te_ap, te_f1_tuned, _ = compute_metrics(te_y_np, te_p, thresh=th)
    _, _, te_f1_05, _ = compute_metrics(te_y_np, te_p, thresh=None)
    return {'val_auc': best_val_auc, 'test_auc': te_auc, 'test_mAP': te_ap, 'test_f1_tuned': te_f1_tuned, 'test_f1_05': te_f1_05}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--global-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    parser.add_argument('--local-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_local_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/baselines_val_f1'))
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

    arms = ['attn_mil', 'trans_mil', 'ds_mil', 'clip_adapter', 'tip_adapter', 'local_global_full']
    display_names = {
        'attn_mil': 'ABMIL',
        'trans_mil': 'Transformer-MIL',
        'ds_mil': 'DSMIL-inspired',
        'clip_adapter': 'CLIP-Adapter (bag-adapted)',
        'tip_adapter': 'Tip-Adapter-F (bag-adapted)',
        'local_global_full': 'Local-Global Concept MIL (Ours)',
    }
    subset_seeds = [1024, 2024, 3407]
    fracs = [0.02, 0.05]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    md_lines = [
        '# CT-RATE 基线校准与验证集阈值 F1 重估（3 Subset Seeds × 5 Folds = 15 Runs）',
        '',
        '| 训练比例 | 方法 | Test AUC | Test mAP | F1@0.5 | Val-Tuned F1 |',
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

                for arm in ['attn_mil', 'trans_mil', 'ds_mil', 'clip_adapter', 'tip_adapter']:
                    r = run_baseline_val_f1(
                        arm, tr_x_all[tr_idx], tr_y_all[tr_idx], tr_x_all[va_idx], tr_y_all[va_idx],
                        te_x, te_y, text_diff, device, model_seed=m_seed, epochs=args.epochs,
                    )
                    summary[tag][arm].append(r)

                r_ours = train_eval_matched(
                    tr_x_all[tr_idx], tr_lf_all[tr_idx], tr_ls_all[tr_idx], tr_y_all[tr_idx],
                    tr_x_all[va_idx], tr_lf_all[va_idx], tr_ls_all[va_idx], tr_y_all[va_idx],
                    te_x, te_lf, te_ls, te_y, text_diff, device, model_seed=m_seed,
                    use_local_score=True, use_local_res=True, epochs=args.epochs,
                )
                r_ours.pop('te_prob')
                summary[tag]['local_global_full'].append({
                    'val_auc': r_ours['val_auc'],
                    'test_auc': r_ours['test_auc'],
                    'test_mAP': r_ours['test_mAP'],
                    'test_f1_tuned': r_ours['test_f1'],
                    'test_f1_05': float('nan'),
                })

        print(f'\n=== CT-RATE {tag} ({n_ex} patients, 15 runs) ===', flush=True)
        for arm in arms:
            rs = summary[tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            f1t = [r['test_f1_tuned'] for r in rs]
            f105 = [r['test_f1_05'] for r in rs]
            f105_str = f'{np.nanmean(f105):.4f}' if not np.isnan(f105[0]) else '  --  '
            print(
                f'  {display_names[arm]:34s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} '
                f'| mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} '
                f'| F1@0.5={f105_str} | Val-F1={np.mean(f1t):.4f}+-{np.std(f1t, ddof=1):.4f}',
                flush=True,
            )
            md_lines.append(
                f'| {tag} ({n_ex}人) | {display_names[arm]} | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{f105_str.strip()} | '
                f'{np.mean(f1t):.4f} ± {np.std(f1t, ddof=1):.4f} |'
            )

    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
