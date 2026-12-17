"""Isolated local-branch intervention on CT-RATE (2%=48, 5%=120 patients).

Fixes the real medical global_prior (text_diff) across ALL 5 arms and ONLY varies the 14x14 local branch:
1. global_only            : no local branch
2. local_real             : real 14x14 medical concept-query local branch
3. local_random_matched   : norm-matched random 14x14 local query (global prior kept real!)
4. local_shuffled_medical : deranged medical 14x14 local query (global prior kept real!)
5. local_uniform_patch    : true 14x14 uniform patch pooling (global prior kept real!)

Also performs trained-checkpoint masking on local_real and saves ALL per-run predictions & indices.
"""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_ct_rate_causal_ablation import (
    MatchedConceptMIL,
    compute_metrics,
    paired_bootstrap_ci,
    set_seed,
    tune_val_thresholds,
)


def train_eval_isolated(tr_x, tr_lf, tr_ls, tr_y, va_x, va_lf, va_ls, va_y, te_x, te_lf, te_ls, te_y,
                        prior_dirs, device, model_seed, use_local_score=True, use_local_res=True,
                        do_mask_eval=False, epochs=60):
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

        mask_res = None
        if do_mask_eval:
            gp, lp, gr, lr = parts
            b = model.prior_bias.unsqueeze(0)
            p_no_lp = torch.sigmoid(gp + gr + lr + b).cpu().numpy()
            p_no_lr = torch.sigmoid(gp + lp + gr + b).cpu().numpy()
            p_no_loc = torch.sigmoid(gp + gr + b).cpu().numpy()
            mask_res = {
                'full_auc': compute_metrics(te_y_np, te_p)[0],
                'no_l_prior_auc': compute_metrics(te_y_np, p_no_lp)[0],
                'no_l_res_auc': compute_metrics(te_y_np, p_no_lr)[0],
                'no_any_local_auc': compute_metrics(te_y_np, p_no_loc)[0],
            }

    te_auc, te_ap, te_f1, _ = compute_metrics(te_y_np, te_p, thresh=th)
    return {
        'val_auc': best_val_auc,
        'test_auc': te_auc,
        'test_mAP': te_ap,
        'test_f1': te_f1,
        'logit_mags': {'g_prior': mags[0], 'l_prior': mags[1], 'g_res': mags[2], 'l_res': mags[3]},
        'mask_eval': mask_res,
        'te_prob': te_p,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--global-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    parser.add_argument('--local-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_local_cache.pt'))
    parser.add_argument('--uniform-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_uniform_patch_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/isolated_local_ablation'))
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    g = torch.load(args.global_cache, map_location='cpu', weights_only=False)
    l = torch.load(args.local_cache, map_location='cpu', weights_only=False)
    u = torch.load(args.uniform_cache, map_location='cpu', weights_only=False)

    tr_x_all, tr_y_all, tr_folds = g['train_feats'].float(), g['train_labels'].float(), g['train_folds']
    te_x, te_y = g['test_feats'].float(), g['test_labels'].float()
    text_diff = g['text_pos_neg'][:, 0] - g['text_pos_neg'][:, 1]

    gen2 = torch.Generator().manual_seed(74123)
    rp = F.normalize(torch.randn(text_diff.shape, generator=gen2), dim=-1)
    rn = F.normalize(torch.randn(text_diff.shape, generator=gen2), dim=-1)
    rand_diff_raw = rp - rn
    norm_ratio = text_diff.norm(dim=-1, keepdim=True) / rand_diff_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    tr_lf_all, tr_ls_all = l['train_local_feats'].float(), l['train_local_scores'].float()
    tr_rf_all, tr_rs_all = l['train_rand_feats'].float(), l['train_rand_scores'].float() * norm_ratio.view(1, -1)
    te_lf, te_ls = l['test_local_feats'].float(), l['test_local_scores'].float()
    te_rf, te_rs = l['test_rand_feats'].float(), l['test_rand_scores'].float() * norm_ratio.view(1, -1)

    shuf_perm = torch.tensor([(c + 5) % 18 for c in range(18)], dtype=torch.long)
    tr_lf_shuf, tr_ls_shuf = tr_lf_all[:, shuf_perm, :], tr_ls_all[:, shuf_perm]
    te_lf_shuf, te_ls_shuf = te_lf[:, shuf_perm, :], te_ls[:, shuf_perm]

    tr_uf_all = u['train_uniform_feats'].float().unsqueeze(1).expand(-1, 18, -1)
    tr_us_all = u['train_uniform_scores'].float()
    te_uf = u['test_uniform_feats'].float().unsqueeze(1).expand(-1, 18, -1)
    te_us = u['test_uniform_scores'].float()

    arms = ['global_only', 'local_real', 'local_random_matched', 'local_shuffled_medical', 'local_uniform_patch']
    subset_seeds = [1024, 2024, 3407]
    fracs = [0.02, 0.05]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    md_lines = [
        '# CT-RATE 真正隔离局部分支消融（固定真实 Global Prior，15 Runs）',
        '',
        '| 训练比例 | 方法 | 单模型 AUC (Mean±SD) | 单模型 mAP (Mean±SD) | 15模型集成 AUC | 15模型集成 mAP | vs `local_real` 胜率 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]

    te_y_np = te_y.numpy()
    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        summary[tag] = {a: [] for a in arms}
        per_run_probs = {a: [] for a in arms}
        run_meta = []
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
                run_meta.append({'subset_seed': s_seed, 'fold': fold, 'model_seed': m_seed, 'tr_idx': tr_idx.numpy(), 'va_idx': va_idx.numpy()})

                cfg_map = {
                    'global_only': (tr_lf_all, tr_ls_all, te_lf, te_ls, False, False, False),
                    'local_real': (tr_lf_all, tr_ls_all, te_lf, te_ls, True, True, True),
                    'local_random_matched': (tr_rf_all, tr_rs_all, te_rf, te_rs, True, True, False),
                    'local_shuffled_medical': (tr_lf_shuf, tr_ls_shuf, te_lf_shuf, te_ls_shuf, True, True, False),
                    'local_uniform_patch': (tr_uf_all, tr_us_all, te_uf, te_us, True, True, False),
                }
                for arm in arms:
                    lf_p, ls_p, lf_t, ls_t, u_ls, u_lr, do_mask = cfg_map[arm]
                    r = train_eval_isolated(
                        tr_x_all[tr_idx], lf_p[tr_idx], ls_p[tr_idx], tr_y_all[tr_idx],
                        tr_x_all[va_idx], lf_p[va_idx], ls_p[va_idx], tr_y_all[va_idx],
                        te_x, lf_t, ls_t, te_y, text_diff, device, model_seed=m_seed,
                        use_local_score=u_ls, use_local_res=u_lr, do_mask_eval=do_mask, epochs=args.epochs,
                    )
                    per_run_probs[arm].append(r.pop('te_prob'))
                    summary[tag][arm].append(r)

        print(f'\n=== CT-RATE Isolated Local {tag} ({n_ex} patients, 15 runs, FIXED real global prior) ===', flush=True)
        for arm in arms:
            rs = summary[tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            ens_p = np.mean(np.stack(per_run_probs[arm], axis=0), axis=0)
            ens_auc, ens_ap, _, _ = compute_metrics(te_y_np, ens_p)
            wins = sum(1 for r1, r2 in zip(summary[tag]['local_real'], rs) if r1['test_auc'] > r2['test_auc']) if arm != 'local_real' else 15
            win_str = f'{wins}/15' if arm != 'local_real' else '--'
            print(
                f'  {arm:24s} | Single AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} '
                f'| mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} '
                f'| Ens AUC={ens_auc:.4f} mAP={ens_ap:.4f} | local_real wins={win_str}',
                flush=True,
            )
            md_lines.append(
                f'| {tag} ({n_ex}人) | `{arm}` | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{ens_auc:.4f} | {ens_ap:.4f} | {win_str} |'
            )

        # Checkpoint masking summary on local_real
        me = [r['mask_eval'] for r in summary[tag]['local_real']]
        print(
            f'  [Trained local_real Masking] full={np.mean([m["full_auc"] for m in me]):.4f} '
            f'| -l_prior={np.mean([m["no_l_prior_auc"] for m in me]):.4f} '
            f'| -l_res={np.mean([m["no_l_res_auc"] for m in me]):.4f} '
            f'| -both_local={np.mean([m["no_any_local_auc"] for m in me]):.4f}',
            flush=True,
        )

        # Ensemble paired bootstrap CI
        ens_real = np.mean(np.stack(per_run_probs['local_real'], axis=0), axis=0)
        for cmp_arm in [a for a in arms if a != 'local_real']:
            ens_cmp = np.mean(np.stack(per_run_probs[cmp_arm], axis=0), axis=0)
            da, a_lo, a_hi, dp, p_lo, p_hi = paired_bootstrap_ci(te_y_np, ens_real, ens_cmp)
            print(f'    [Ens Bootstrap] vs {cmp_arm:22s}: dAUC={da:+.4f} [{a_lo:+.4f}, {a_hi:+.4f}] | dmAP={dp:+.4f} [{p_lo:+.4f}, {p_hi:+.4f}]', flush=True)

        np.savez(
            args.out_dir / f'per_run_preds_{tag.replace("%", "pct")}.npz',
            y_true=te_y_np,
            **{arm: np.stack(per_run_probs[arm], axis=0) for arm in arms},
        )

    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved isolated local ablation to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
