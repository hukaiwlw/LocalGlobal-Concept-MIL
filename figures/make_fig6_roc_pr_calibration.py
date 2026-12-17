"""Generate Fig. 6 (ROC & PR curves) and calibration metrics (ECE, Brier) from saved .npz predictions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.titlesize': 9.5,
    'axes.labelsize': 9,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
})


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def main():
    out_dir = Path('/home/root/zhongshan/MIL/CT-RATE/latex/figures')
    out_dir.mkdir(parents=True, exist_ok=True)

    ct2 = np.load('/home/root/zhongshan/MIL/CT-RATE/reports/isolated_local_ablation/per_run_preds_2pct.npz')
    ct5 = np.load('/home/root/zhongshan/MIL/CT-RATE/reports/isolated_local_ablation/per_run_preds_5pct.npz')
    st5 = np.load('/home/root/zhongshan/MIL/STOIC2021/reports/isolated_ci/per_run_preds_5pct.npz')
    st10 = np.load('/home/root/zhongshan/MIL/STOIC2021/reports/isolated_ci/per_run_preds_10pct.npz')

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))

    # (a) CT-RATE 2% Macro-ROC (15-run ensemble)
    ax = axes[0, 0]
    yt_ct = ct2['y_true']
    grid_fpr = np.linspace(0.0, 1.0, 200)
    for arm, lbl, col, ls in [
        ('local_real', 'local_real (Ours)', '#c0392b', '-'),
        ('local_uniform_patch', 'local_uniform_patch', '#2980b9', '--'),
        ('global_only', 'global_only', '#27ae60', '-.'),
        ('local_random_matched', 'local_random_matched', '#7f8c8d', ':'),
    ]:
        prob = ct2[arm].mean(axis=0)
        tprs = []
        for c in range(18):
            fpr, tpr, _ = roc_curve(yt_ct[:, c], prob[:, c])
            tprs.append(np.interp(grid_fpr, fpr, tpr))
        mean_tpr = np.mean(tprs, axis=0)
        m_auc = np.mean([roc_auc_score(yt_ct[:, c], prob[:, c]) for c in range(18)])
        ax.plot(grid_fpr, mean_tpr, color=col, linestyle=ls, linewidth=1.8, label=f'{lbl} ({m_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=0.8)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('Macro-Averaged True Positive Rate')
    ax.set_title('(a) CT-RATE 2% (48 pts) Macro-ROC')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(frameon=False, loc='lower right')

    # (b) CT-RATE 2% PR curves on Consolidation (idx 15) & Cardiomegaly (idx 2)
    ax = axes[0, 1]
    for c_idx, cname, col in [(15, 'Consolidation', '#c0392b'), (2, 'Cardiomegaly', '#2980b9')]:
        for arm, ls, tag in [('local_real', '-', 'Ours'), ('global_only', '--', 'Global')]:
            prob = ct2[arm].mean(axis=0)[:, c_idx]
            prec, rec, _ = precision_recall_curve(yt_ct[:, c_idx], prob)
            ap = average_precision_score(yt_ct[:, c_idx], prob)
            ax.plot(rec, prec, color=col, linestyle=ls, linewidth=1.8, label=f'{cname} {tag} (AP={ap:.3f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('(b) CT-RATE 2% Focal PR Curves')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(frameon=False, loc='upper right')

    # (c) STOIC2021 5% ROC (5-run ensemble)
    ax = axes[1, 0]
    yt_st = st5['y_true']
    for arm, lbl, col, ls in [
        ('Transformer-MIL', 'Transformer-MIL', '#8e44ad', '-.'),
        ('ABMIL', 'ABMIL', '#16a085', ':'),
        ('local_real', 'local_real (Ours)', '#c0392b', '-'),
        ('Tip-Adapter-F', 'Tip-Adapter-F', '#e67e22', '--'),
        ('global_only', 'global_only', '#2980b9', '--'),
        ('local_random_matched', 'local_random_matched', '#7f8c8d', ':'),
    ]:
        prob = st5[arm].mean(axis=0)
        fpr, tpr, _ = roc_curve(yt_st, prob)
        auc = roc_auc_score(yt_st, prob)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.6, label=f'{lbl} ({auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=0.8)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('(c) STOIC2021 5% (15 pts) Holdout ROC')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(frameon=False, loc='lower right', fontsize=7.0)

    # (d) STOIC2021 10% PR curve (5-run ensemble)
    ax = axes[1, 1]
    for arm, lbl, col, ls in [
        ('ABMIL', 'ABMIL', '#16a085', ':'),
        ('local_real', 'local_real (Ours)', '#c0392b', '-'),
        ('Transformer-MIL', 'Transformer-MIL', '#8e44ad', '-.'),
        ('Tip-Adapter-F', 'Tip-Adapter-F', '#e67e22', '--'),
        ('global_only', 'global_only', '#2980b9', '--'),
        ('local_random_matched', 'local_random_matched', '#7f8c8d', ':'),
    ]:
        prob = st10[arm].mean(axis=0)
        prec, rec, _ = precision_recall_curve(yt_st, prob)
        ap = average_precision_score(yt_st, prob)
        ax.plot(rec, prec, color=col, linestyle=ls, linewidth=1.6, label=f'{lbl} ({ap:.4f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('(d) STOIC2021 10% (30 pts) Holdout PR Curve')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(frameon=False, loc='lower left')

    plt.tight_layout()
    fig.savefig(out_dir / 'fig6_roc_pr_curves.pdf')
    fig.savefig(out_dir / 'fig6_roc_pr_curves.png', dpi=300)
    plt.close(fig)

    # Print calibration stats (Brier & ECE)
    lines = ['# Calibration & Brier Score Summary', '']
    for name, d, arms in [
        ('CT-RATE 2%', ct2, ['global_only', 'local_uniform_patch', 'local_random_matched', 'local_real']),
        ('CT-RATE 5%', ct5, ['global_only', 'local_uniform_patch', 'local_random_matched', 'local_real']),
        ('STOIC2021 5%', st5, ['ABMIL', 'Tip-Adapter-F', 'global_only', 'local_random_matched', 'local_real']),
        ('STOIC2021 10%', st10, ['ABMIL', 'Tip-Adapter-F', 'global_only', 'local_random_matched', 'local_real']),
    ]:
        yt_f = d['y_true'].reshape(-1)
        lines.append(f'## {name}')
        for arm in arms:
            p_ens = d[arm].mean(axis=0).reshape(-1)
            brier = brier_score_loss(yt_f, p_ens)
            ece = compute_ece(yt_f, p_ens)
            lines.append(f'- `{arm}`: Brier={brier:.4f}, ECE={ece:.4f}')
        lines.append('')
    out_md = Path('/home/root/zhongshan/MIL/CT-RATE/reports/isolated_local_ablation/calibration_summary.md')
    out_md.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
