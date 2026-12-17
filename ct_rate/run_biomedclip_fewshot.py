"""5-fold few-shot benchmark on frozen BiomedCLIP features (2%, 5%, 10%, 20%).

Compares strictly paired arms on the exact same training subsets and seeds:
- Pure-image baselines: mean_mil, attn_mil, trans_mil, ds_mil
- Semantic prior + residual: text_prior_fusion, random_prior_fusion
- Proposed Semantic-Guided Slice Routing: semantic_routed_mil, random_routed_mil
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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    aucs, aps, f1s = [], [], []
    for j in range(y_true.shape[1]):
        yt, yp = y_true[:, j], y_prob[:, j]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, yp)))
        aps.append(float(average_precision_score(yt, yp)))
        f1s.append(float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0)))
    return float(np.mean(aucs)), float(np.mean(aps)), float(np.mean(f1s))


class FrozenMILModel(nn.Module):
    def __init__(self, arm: str, dim: int = 512, num_classes: int = 18, prior_dirs: torch.Tensor = None):
        super().__init__()
        self.arm = arm
        if arm == 'mean_mil':
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, num_classes))
        elif arm == 'attn_mil':
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, num_classes))
        elif arm == 'trans_mil':
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            nn.init.normal_(self.cls_token, std=0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=8, dim_feedforward=dim * 2,
                dropout=0.2, activation='gelu', batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, num_classes))
        elif arm == 'ds_mil':
            self.inst_cls = nn.Linear(dim, num_classes)
            self.q_proj = nn.Linear(dim, 128)
            self.v_proj = nn.Linear(dim, dim)
            self.bag_cls = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, num_classes))
        elif arm in ('text_prior_fusion', 'random_prior_fusion'):
            self.register_buffer('prior_dirs', prior_dirs.clone())  # (C, D)
            self.prior_scale = nn.Parameter(torch.full((num_classes,), 20.0))
            self.prior_bias = nn.Parameter(torch.zeros(num_classes))
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.residual_head = nn.Sequential(
                nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
            )
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)
        elif arm in ('semantic_routed_mil', 'random_routed_mil'):
            self.register_buffer('prior_dirs', prior_dirs.clone())  # (C, D)
            self.prior_scale = nn.Parameter(torch.full((num_classes,), 20.0))
            self.prior_bias = nn.Parameter(torch.zeros(num_classes))
            self.inst_res = nn.Linear(dim, num_classes)
            nn.init.zeros_(self.inst_res.weight)
            nn.init.zeros_(self.inst_res.bias)
            self.q_proj = nn.Linear(dim, 128)
            self.v_proj = nn.Linear(dim, dim)
            self.bag_res = nn.Sequential(
                nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
            )
            nn.init.zeros_(self.bag_res[-1].weight)
            nn.init.zeros_(self.bag_res[-1].bias)
        else:
            raise ValueError(arm)

    def forward(self, x: torch.Tensor):
        # x: (B, S, D)
        if self.arm == 'mean_mil':
            bag = F.normalize(x.mean(dim=1), dim=-1)
            return self.head(bag)
        if self.arm == 'attn_mil':
            w = F.softmax(self.attn(x).squeeze(-1), dim=1).unsqueeze(-1)
            bag = F.normalize((w * x).sum(dim=1), dim=-1)
            return self.head(bag)
        if self.arm == 'trans_mil':
            cls_tok = self.cls_token.expand(x.shape[0], -1, -1)
            h = self.encoder(torch.cat([cls_tok, x], dim=1))
            bag = F.normalize(h[:, 0], dim=-1)
            return self.head(bag)
        if self.arm == 'ds_mil':
            inst_logits = self.inst_cls(x)  # (B, S, C)
            max_logits, max_idx = inst_logits.max(dim=1)  # (B, C)
            # Critical instance weighted by top overall anomaly score
            top_slice_idx = inst_logits.max(dim=-1).values.argmax(dim=1)  # (B,)
            crit = x[torch.arange(x.shape[0], device=x.device), top_slice_idx]  # (B, D)
            q_all = self.q_proj(x)
            q_crit = self.q_proj(crit).unsqueeze(1)
            attn_w = F.softmax((q_all * q_crit).sum(dim=-1) / (128.0 ** 0.5), dim=1).unsqueeze(-1)
            bag = F.normalize((attn_w * self.v_proj(x)).sum(dim=1), dim=-1)
            return 0.5 * (max_logits + self.bag_cls(bag))

        slice_sim = torch.einsum('bsd,cd->bsc', x, self.prior_dirs)  # (B, S, C)
        if self.arm in ('text_prior_fusion', 'random_prior_fusion'):
            prior_logits = slice_sim.mean(dim=1) * self.prior_scale.unsqueeze(0) + self.prior_bias.unsqueeze(0)
            w = F.softmax(self.attn(x).squeeze(-1), dim=1).unsqueeze(-1)
            bag = F.normalize((w * x).sum(dim=1), dim=-1)
            return prior_logits + self.residual_head(bag)

        # semantic_routed_mil / random_routed_mil:
        # Semantic prior + Dual-Stream (instance max-slice + semantic-critical attention bag) residual
        prior_logits = slice_sim.mean(dim=1) * self.prior_scale.unsqueeze(0) + self.prior_bias.unsqueeze(0)
        inst_logits = prior_logits.unsqueeze(1) * 0.0 + slice_sim * self.prior_scale.unsqueeze(0) + self.inst_res(x)
        max_inst_res = (slice_sim * self.prior_scale.unsqueeze(0) + self.inst_res(x)).max(dim=1).values - slice_sim.mean(dim=1) * self.prior_scale.unsqueeze(0)
        top_slice_idx = inst_logits.max(dim=-1).values.argmax(dim=1)
        crit = x[torch.arange(x.shape[0], device=x.device), top_slice_idx]
        q_all = self.q_proj(x)
        q_crit = self.q_proj(crit).unsqueeze(1)
        attn_w = F.softmax((q_all * q_crit).sum(dim=-1) / (128.0 ** 0.5), dim=1).unsqueeze(-1)
        bag = F.normalize((attn_w * self.v_proj(x)).sum(dim=1), dim=-1)
        return prior_logits + 0.5 * (max_inst_res + self.bag_res(bag))


def train_and_eval_one(arm, tr_x, tr_y, va_x, va_y, te_x, te_y, prior_dirs, device, model_seed, epochs=60):
    set_seed(model_seed)
    model = FrozenMILModel(arm, dim=tr_x.shape[-1], num_classes=tr_y.shape[-1], prior_dirs=prior_dirs).to(device)

    pos = tr_y.sum(dim=0).clamp_min(1.0)
    neg = (tr_y.shape[0] - pos).clamp_min(1.0)
    pos_weight = (neg / pos).clamp(1.0, 15.0).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_x_d, tr_y_d = tr_x.to(device), tr_y.to(device)
    va_x_d, te_x_d = va_x.to(device), te_x.to(device)
    va_y_np, te_y_np = va_y.numpy(), te_y.numpy()

    best_val_auc = -1.0
    best_state = None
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/reports/biomedclip_fewshot_v2'))
    parser.add_argument('--subset-seed', type=int, default=1024)
    parser.add_argument('--model-seed', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    tr_feats_all = cache['train_feats'].float()
    tr_labels_all = cache['train_labels'].float()
    tr_folds = cache['train_folds']
    te_feats = cache['test_feats'].float()
    te_labels = cache['test_labels'].float()
    text_diff = cache['text_pos_neg'][:, 0] - cache['text_pos_neg'][:, 1]

    gen = torch.Generator().manual_seed(74123)
    rand_diff = F.normalize(torch.randn(text_diff.shape, generator=gen), dim=-1)

    with torch.no_grad():
        zs_scores = torch.einsum('bsd,cd->bsc', te_feats.to(device), text_diff.to(device)).mean(dim=1)
        zs_probs = torch.sigmoid(zs_scores * 20.0).cpu().numpy()
    zs_auc, zs_ap, _ = compute_metrics(te_labels.numpy(), zs_probs)
    print(f'[Zero-Shot BiomedCLIP] test_auc={zs_auc:.4f} | test_mAP={zs_ap:.4f}', flush=True)

    fracs = [0.02, 0.05, 0.10, 0.20]
    arms = [
        'mean_mil', 'attn_mil', 'trans_mil', 'ds_mil',
        'random_prior_fusion', 'text_prior_fusion',
        'random_routed_mil', 'semantic_routed_mil',
    ]
    all_results = {'zero_shot': {'test_auc': zs_auc, 'test_mAP': zs_ap}, 'runs': {}}

    md_lines = [
        '# CT-RATE 少样本跨模态 MIL 完整基准（5 折 Mean ± SD）',
        '',
        f'- Zero-Shot BiomedCLIP (0 例): `test_auc = {zs_auc:.4f}`, `test_mAP = {zs_ap:.4f}`',
        '',
        '| 训练比例 (人数) | 方法 | Test AUC (Mean±SD) | Test mAP (Mean±SD) | Test F1 (Mean±SD) |',
        '|---|---|---:|---:|---:|',
    ]

    for frac in fracs:
        tag = f'{int(round(frac * 100))}%'
        all_results['runs'][tag] = {arm: [] for arm in arms}
        n_train_example = 0
        for fold in range(5):
            tr_mask = tr_folds != fold
            va_mask = tr_folds == fold
            tr_x_full, tr_y_full = tr_feats_all[tr_mask], tr_labels_all[tr_mask]
            va_x, va_y = tr_feats_all[va_mask], tr_labels_all[va_mask]

            rng = random.Random(args.subset_seed + fold)
            idxs = list(range(tr_x_full.shape[0]))
            rng.shuffle(idxs)
            keep_n = max(1, int(round(len(idxs) * frac)))
            n_train_example = keep_n
            sel = sorted(idxs[:keep_n])
            tr_x, tr_y = tr_x_full[sel], tr_y_full[sel]

            for arm in arms:
                if arm in ('text_prior_fusion', 'semantic_routed_mil'):
                    p_dirs = text_diff
                elif arm in ('random_prior_fusion', 'random_routed_mil'):
                    p_dirs = rand_diff
                else:
                    p_dirs = None
                res = train_and_eval_one(
                    arm, tr_x, tr_y, va_x, va_y, te_feats, te_labels,
                    p_dirs, device, model_seed=args.model_seed + fold, epochs=args.epochs,
                )
                all_results['runs'][tag][arm].append(res)

        print(f'\n=== {tag} ({n_train_example} patients/fold, 5-fold Mean+-SD) ===', flush=True)
        for arm in arms:
            rs = all_results['runs'][tag][arm]
            aucs = [r['test_auc'] for r in rs]
            aps = [r['test_mAP'] for r in rs]
            f1s = [r['test_f1'] for r in rs]
            print(f'  {arm:22s} | AUC={np.mean(aucs):.4f}+-{np.std(aucs, ddof=1):.4f} | '
                  f'mAP={np.mean(aps):.4f}+-{np.std(aps, ddof=1):.4f} | '
                  f'F1={np.mean(f1s):.4f}+-{np.std(f1s, ddof=1):.4f}', flush=True)
            md_lines.append(
                f'| {tag} ({n_train_example}人) | `{arm}` | '
                f'{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} | '
                f'{np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | '
                f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} |'
            )

        # Paired t-test for semantic_routed_mil vs key baselines
        ours = [r['test_auc'] for r in all_results['runs'][tag]['semantic_routed_mil']]
        for cmp_arm in ('attn_mil', 'trans_mil', 'ds_mil', 'random_routed_mil'):
            other = [r['test_auc'] for r in all_results['runs'][tag][cmp_arm]]
            _, pval = stats.ttest_rel(ours, other)
            diff = np.mean(np.array(ours) - np.array(other))
            print(f'    [Paired t-test] semantic_routed_mil - {cmp_arm:18s}: {diff:+.4f} (p={pval:.4f})', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'summary.json').write_text(json.dumps(all_results, indent=2), encoding='utf-8')
    (args.out_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'\nSaved summary to {args.out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
