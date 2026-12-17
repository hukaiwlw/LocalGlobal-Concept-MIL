"""Generate publication-ready PDF/PNG figures (Fig. 2 & Fig. 3) and clinical/per-class stats from saved .npz/.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, recall_score, roc_auc_score

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
})

LABELS_18 = [
    'Medical material', 'Arterial wall calcification', 'Cardiomegaly', 'Pericardial effusion',
    'Coronary artery wall calc.', 'Hiatal hernia', 'Lymphadenopathy', 'Emphysema',
    'Atelectasis', 'Lung nodule', 'Lung opacity', 'Pulmonary fibrotic sequela',
    'Pleural effusion', 'Mosaic attenuation', 'Peribronchial thickening', 'Consolidation',
    'Bronchiectasis', 'Interlobular septal thick.',
]


def make_fig2(out_dir: Path):
    ct_base = json.loads(Path('/home/root/zhongshan/MIL/CT-RATE/reports/baselines_val_f1/summary.json').read_text())
    covid = json.loads(Path('/home/root/zhongshan/MIL/COVID-CT/reports/fewshot_sota/summary.json').read_text())
    stoic = json.loads(Path('/home/root/zhongshan/MIL/STOIC2021/reports/isolated_ci/summary.json').read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))

    # (a) CT-RATE 2% & 5% SOTA comparison (mAP & AUC)
    ax = axes[0]
    methods = ['attn_mil', 'trans_mil', 'ds_mil', 'clip_adapter', 'local_global_full']
    m_names = ['ABMIL', 'Trans-MIL', 'DSMIL*', 'CLIP-Adp', 'Ours']
    colors = ['#7f8c8d', '#95a5a6', '#5d6d7e', '#e67e22', '#c0392b']
    x = np.arange(2)
    w = 0.15
    for i, (m, mn, col) in enumerate(zip(methods, m_names, colors)):
        vals = [np.mean([r['test_auc'] for r in ct_base[b][m]]) for b in ('2%', '5%')]
        stds = [np.std([r['test_auc'] for r in ct_base[b][m]], ddof=1) for b in ('2%', '5%')]
        ax.bar(x + (i - 2) * w, vals, w, yerr=stds, capsize=2, label=mn, color=col, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(['2% (48 pts)', '5% (120 pts)'])
    ax.set_ylim(0.64, 0.76)
    ax.set_ylabel('Test Macro-AUC')
    ax.set_title('(a) CT-RATE Multi-Label (15 runs)')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc='upper left')

    # (b) Trained checkpoint masking on CT-RATE
    ax = axes[1]
    stages = ['Full\nModel', 'Mask\nl_prior', 'Mask\nl_res', 'Mask Both\nLocal']
    auc_2 = [0.7206, 0.7078, 0.7069, 0.7041]
    auc_5 = [0.7381, 0.7265, 0.7185, 0.7184]
    sx = np.arange(len(stages))
    ax.plot(sx, auc_2, marker='o', linewidth=2.0, color='#2980b9', label='2% (48 pts)')
    ax.plot(sx, auc_5, marker='s', linewidth=2.0, color='#c0392b', label='5% (120 pts)')
    for xi, y2, y5 in zip(sx, auc_2, auc_5):
        ax.annotate(f'{y2:.4f}', (xi, y2), textcoords='offset points', xytext=(0, -12), ha='center', fontsize=7.5, color='#2980b9')
        ax.annotate(f'{y5:.4f}', (xi, y5), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7.5, color='#c0392b')
    ax.set_xticks(sx)
    ax.set_xticklabels(stages)
    ax.set_ylim(0.695, 0.750)
    ax.set_ylabel('Test Macro-AUC')
    ax.set_title('(b) Checkpoint Local-Branch Masking')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(frameon=False, loc='lower left')

    # (c) Sample-efficiency crossover on STOIC2021 (N=397)
    ax = axes[2]
    budgets = ['5%', '10%', '20%']
    bx = np.array([15, 30, 60])
    for m, lbl, col, mk in [
        ('local_real', 'Local-Global (Ours)', '#c0392b', 'o'),
        ('global_only', 'Global-Only', '#2980b9', '^'),
        ('Tip-Adapter-F', 'Tip-Adapter-F', '#e67e22', 'D'),
        ('ABMIL', 'ABMIL (Pure Visual)', '#7f8c8d', 's'),
    ]:
        ys = [np.mean([r['test_auc'] for r in stoic[b][m]]) for b in budgets]
        ax.plot(bx, ys, marker=mk, linewidth=2.0, color=col, label=lbl)
    ax.set_xticks(bx)
    ax.set_xticklabels(['5% (15)', '10% (30)', '20% (60)'])
    ax.set_ylim(0.62, 0.725)
    ax.set_xlabel('Labeled Training Patients')
    ax.set_ylabel('Test AUC (STOIC2021 Holdout)')
    ax.set_title('(c) Binary Sample-Efficiency Crossover')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(frameon=False, loc='lower right')

    plt.tight_layout()
    fig.savefig(out_dir / 'fig2_main_and_crossover.pdf')
    fig.savefig(out_dir / 'fig2_main_and_crossover.png', dpi=300)
    plt.close(fig)


def make_fig3_and_per_class(out_dir: Path, report_dir: Path):
    lines = ['# CT-RATE 18-Class Per-Abnormality Breakdown (`local_real` vs `global_only`, 15 runs)', '']
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharey=True)

    order = None
    for idx_b, (tag, npz_name, ax) in enumerate([
        ('2% (48 patients)', 'per_run_preds_2pct.npz', axes[0]),
        ('5% (120 patients)', 'per_run_preds_5pct.npz', axes[1]),
    ]):
        d = np.load(Path('/home/root/zhongshan/MIL/CT-RATE/reports/isolated_local_ablation') / npz_name)
        yt = d['y_true']
        pr_real = d['local_real']    # (15, 1304, 18)
        pr_glob = d['global_only']   # (15, 1304, 18)

        d_auc, d_ap, auc_r_m, auc_g_m, ap_r_m, ap_g_m = [], [], [], [], [], []
        for c in range(18):
            ar = [roc_auc_score(yt[:, c], pr_real[r, :, c]) for r in range(pr_real.shape[0])]
            ag = [roc_auc_score(yt[:, c], pr_glob[r, :, c]) for r in range(pr_glob.shape[0])]
            pr = [average_precision_score(yt[:, c], pr_real[r, :, c]) for r in range(pr_real.shape[0])]
            pg = [average_precision_score(yt[:, c], pr_glob[r, :, c]) for r in range(pr_glob.shape[0])]
            auc_r_m.append(float(np.mean(ar)))
            auc_g_m.append(float(np.mean(ag)))
            ap_r_m.append(float(np.mean(pr)))
            ap_g_m.append(float(np.mean(pg)))
            d_auc.append(float(np.mean(ar) - np.mean(ag)))
            d_ap.append(float(np.mean(pr) - np.mean(pg)))

        if order is None:
            order = np.argsort(d_ap)

        lines.append(f'## {tag}')
        lines.append('| Abnormality | Pos (Test) | `global_only` AUC | `local_real` AUC | ΔAUC | `global_only` mAP | `local_real` mAP | ΔmAP |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
        for c in reversed(order):
            lines.append(
                f'| {LABELS_18[c]} | {int(yt[:, c].sum())} | {auc_g_m[c]:.4f} | {auc_r_m[c]:.4f} | {d_auc[c]:+.4f} | '
                f'{ap_g_m[c]:.4f} | {ap_r_m[c]:.4f} | {d_ap[c]:+.4f} |'
            )
        lines.append('')

        y_pos = np.arange(18)
        vals = np.array(d_ap)[order]
        cols = ['#c0392b' if v >= 0 else '#7f8c8d' for v in vals]
        ax.barh(y_pos, vals, color=cols, alpha=0.9)
        ax.axvline(0.0, color='black', linewidth=0.8)
        ax.set_yticks(y_pos)
        if idx_b == 0:
            ax.set_yticklabels([LABELS_18[c] for c in order])
        ax.set_xlabel('mAP Gain (local_real − global_only)')
        ax.set_title(f'CT-RATE {tag}')
        ax.grid(axis='x', linestyle='--', alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_dir / 'fig3_ctrate_per_class_gain.pdf')
    fig.savefig(out_dir / 'fig3_ctrate_per_class_gain.png', dpi=300)
    plt.close(fig)
    (report_dir / 'per_class_breakdown.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def compute_stoic_clinical_metrics(report_dir: Path):
    lines = ['# STOIC2021 Clinical Discrimination Metrics (`N=397`, 5-Run Mean ± SD)', '',
             '| Budget | Method | AUC | Sens@0.5 | Spec@0.5 | BalAcc@0.5 |',
             '|---|---|---:|---:|---:|---:|']
    for tag, npz_name in [('5% (15)', 'per_run_preds_5pct.npz'), ('10% (30)', 'per_run_preds_10pct.npz'), ('20% (60)', 'per_run_preds_20pct.npz')]:
        d = np.load(Path('/home/root/zhongshan/MIL/STOIC2021/reports/isolated_ci') / npz_name)
        yt = d['y_true'].astype(int)
        for arm in ['ABMIL', 'Transformer-MIL', 'Tip-Adapter-F', 'global_only', 'local_random_matched', 'local_real']:
            preds = d[arm]  # (5, 397)
            aucs, sens, specs, bals = [], [], [], []
            for r in range(preds.shape[0]):
                yp = preds[r]
                yb = (yp >= 0.5).astype(int)
                aucs.append(roc_auc_score(yt, yp))
                sens.append(recall_score(yt, yb, pos_label=1))
                specs.append(recall_score(yt, yb, pos_label=0))
                bals.append(balanced_accuracy_score(yt, yb))
            lines.append(
                f'| {tag} | {arm} | {np.mean(aucs):.4f}±{np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(sens):.4f} | {np.mean(specs):.4f} | {np.mean(bals):.4f} |'
            )
    (report_dir / 'stoic_clinical_metrics.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    out_dir = Path('/home/root/zhongshan/MIL/CT-RATE/latex/figures')
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path('/home/root/zhongshan/MIL/CT-RATE/reports/isolated_local_ablation')
    make_fig2(out_dir)
    make_fig3_and_per_class(out_dir, report_dir)
    compute_stoic_clinical_metrics(report_dir)
    print('Generated fig2, fig3, per_class_breakdown.md, and stoic_clinical_metrics.md', flush=True)


if __name__ == '__main__':
    main()
