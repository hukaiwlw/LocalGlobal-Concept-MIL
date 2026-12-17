"""8-GPU DDP training & evaluation for CT-RATE MIL (mean_mil, attn_mil, local_concept).

Uses facebook/dinov2-base (224x224 RGB 3-window CT slices) and optional training-only
local concept supervision from frozen Bio_ClinicalBERT queries (inference is image-only).
"""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest(csv_path: Path, data_dir: Path, npy_dir: Path, split_subdir: str):
    records = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        meta_cols = {
            'VolumeName', 'PatientID', 'split', 'fold',
            'hf_subfolder_raw', 'hf_subfolder_fixed',
            'NumberofSlices', 'Findings_EN', 'Impressions_EN',
        }
        label_cols = [c for c in reader.fieldnames if c not in meta_cols]
        for row in reader:
            stem = row['VolumeName'].replace('.nii.gz', '')
            npy_path = npy_dir / split_subdir / f'{stem}.npy'
            npz_path = data_dir / split_subdir / f'{stem}.npz'
            img_path = npy_path if npy_path.exists() else npz_path
            if not img_path.exists():
                continue
            labels = np.array([float(row[c]) for c in label_cols], dtype=np.float32)
            records.append({
                'patient_id': row['PatientID'],
                'fold': int(row['fold']),
                'path': str(img_path),
                'labels': labels,
            })
    return records, label_cols


class CTRateBagDataset(Dataset):
    def __init__(self, records, num_slices: int = 48, is_train: bool = False):
        self.records = records
        self.num_slices = num_slices
        self.is_train = is_train
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        p = rec['path']
        if p.endswith('.npy'):
            arr = np.load(p)
        else:
            with np.load(p) as d:
                arr = d['slices']

        if self.num_slices < arr.shape[0]:
            if self.is_train:
                stride = arr.shape[0] / self.num_slices
                base = np.arange(self.num_slices) * stride
                jitter = np.random.uniform(0, stride, size=self.num_slices)
                inds = np.clip((base + jitter).astype(int), 0, arr.shape[0] - 1)
            else:
                inds = np.linspace(0, arr.shape[0] - 1, self.num_slices, dtype=int)
            arr = arr[inds]

        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
        if self.is_train and random.random() < 0.5:
            x = torch.flip(x, dims=[-1])
        x = (x - self.mean) / self.std
        y = torch.from_numpy(rec['labels'])
        return x, y, rec['patient_id']


class LocalConceptHead(nn.Module):
    """Cross-modal spatial patch attention against frozen medical positive/negative queries."""

    def __init__(self, queries: torch.Tensor, dim: int = 768):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.bias = nn.Parameter(torch.zeros(queries.shape[0]))
        self.register_buffer('queries', queries.clone())

    def forward(self, patch_tokens: torch.Tensor, return_evidence: bool = False):
        # patch_tokens: (B, S, P, D)
        b, s, p, d = patch_tokens.shape
        tokens = F.normalize(self.projection(patch_tokens.float()), dim=-1).reshape(b, s * p, d)
        pos_q = self.queries[:, 0]  # (C, D)
        neg_q = self.queries[:, 1]  # (C, D)
        scores = torch.einsum('btd,cd->btc', tokens, pos_q) / 0.1
        weights = F.softmax(scores, dim=1)
        evidence = F.normalize(torch.einsum('btc,btd->bcd', weights, tokens), dim=-1)
        contrast = (evidence * (pos_q - neg_q).unsqueeze(0)).sum(dim=-1)
        logits = 10.0 * contrast + self.bias.unsqueeze(0)
        return (logits, evidence) if return_evidence else logits


def clip_infonce_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor, temperature: float = 0.07):
    if dist.is_initialized() and dist.get_world_size() > 1:
        import torch.distributed.nn.functional as dist_fn
        all_img = torch.cat(dist_fn.all_gather(img_emb), dim=0)
        all_txt = torch.cat(dist_fn.all_gather(txt_emb), dim=0)
    else:
        all_img, all_txt = img_emb, txt_emb
    logits = (all_img @ all_txt.T) / temperature
    targets = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


class CTRateMIL(nn.Module):
    def __init__(self, arm: str, num_classes: int = 18, backbone_name: str = 'facebook/dinov2-base',
                 queries: torch.Tensor = None, pos_weight: torch.Tensor = None, local_weight: float = 0.1,
                 report_align: bool = False, report_weight: float = 0.1):
        super().__init__()
        self.arm = arm
        self.local_weight = local_weight
        self.report_align = report_align
        self.report_weight = report_weight
        self.backbone = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        if hasattr(self.backbone, 'embeddings') and hasattr(self.backbone.embeddings, 'mask_token'):
            self.backbone.embeddings.mask_token.requires_grad_(False)
        if hasattr(self.backbone, 'pooler') and self.backbone.pooler is not None:
            self.backbone.pooler.requires_grad_(False)
        dim = self.backbone.config.hidden_size

        if arm != 'mean_mil':
            self.slice_attn = nn.Sequential(
                nn.Linear(dim, 256),
                nn.Tanh(),
                nn.Linear(256, 1),
            )
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(0.2),
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )
        if arm in ('local_concept', 'concept_cross_attn'):
            if queries is None:
                raise ValueError(f'queries required for {arm} arm')
            self.local_concept = LocalConceptHead(queries, dim=dim)
            if pos_weight is not None:
                self.register_buffer('concept_pos_weight', pos_weight)
            else:
                self.concept_pos_weight = None
        if arm == 'concept_cross_attn':
            self.concept_cls_w = nn.Parameter(torch.zeros(num_classes, dim))
            nn.init.normal_(self.concept_cls_w, std=0.02)
            self.concept_cls_b = nn.Parameter(torch.zeros(num_classes))
        if report_align:
            self.semantic_image = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            self.semantic_text = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor, targets: torch.Tensor = None, report_emb: torch.Tensor = None):
        # x: (B, S, C, H, W)
        b, s, c, h, w = x.shape
        out = self.backbone(pixel_values=x.view(b * s, c, h, w))
        cls_tok = F.normalize(out.last_hidden_state[:, 0].view(b, s, -1), dim=-1)

        if self.arm == 'mean_mil':
            bag_feat = cls_tok.mean(dim=1)
        else:
            attn_logits = self.slice_attn(cls_tok).squeeze(-1)  # (B, S)
            attn_w = F.softmax(attn_logits, dim=1).unsqueeze(-1)
            bag_feat = F.normalize((attn_w * cls_tok).sum(dim=1), dim=-1)

        logits = self.classifier(bag_feat)
        aux_loss = logits.new_zeros(())

        if self.arm == 'concept_cross_attn':
            patches = out.last_hidden_state[:, 1:].view(b, s, -1, out.last_hidden_state.shape[-1])
            concept_logits, evidence = self.local_concept(patches, return_evidence=True)
            per_concept_logits = (evidence * self.concept_cls_w.unsqueeze(0)).sum(dim=-1) + self.concept_cls_b.unsqueeze(0)
            logits = logits + 0.5 * per_concept_logits
            if self.training and targets is not None:
                aux_loss = aux_loss + self.local_weight * F.binary_cross_entropy_with_logits(
                    concept_logits, targets, pos_weight=self.concept_pos_weight
                )
        elif self.training and self.arm == 'local_concept' and targets is not None:
            patches = out.last_hidden_state[:, 1:].view(b, s, -1, out.last_hidden_state.shape[-1])
            concept_logits = self.local_concept(patches)
            aux_loss = aux_loss + self.local_weight * F.binary_cross_entropy_with_logits(
                concept_logits, targets, pos_weight=self.concept_pos_weight
            )

        if self.training and self.report_align and report_emb is not None:
            img_sem = F.normalize(self.semantic_image(bag_feat.float()), dim=-1)
            txt_sem = F.normalize(self.semantic_text(report_emb.float()), dim=-1)
            aux_loss = aux_loss + self.report_weight * clip_infonce_loss(img_sem, txt_sem)

        return logits, aux_loss


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, label_cols):
    aucs, aps, f1s = [], [], []
    per_class = {}
    for j, name in enumerate(label_cols):
        yt, yp = y_true[:, j], y_prob[:, j]
        if len(np.unique(yt)) < 2:
            continue
        auc = float(roc_auc_score(yt, yp))
        ap = float(average_precision_score(yt, yp))
        f1 = float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))
        aucs.append(auc)
        aps.append(ap)
        f1s.append(f1)
        per_class[name] = {'auc': auc, 'ap': ap, 'f1_05': f1}
    return {
        'macro_auc': float(np.mean(aucs)),
        'mean_ap': float(np.mean(aps)),
        'macro_f1_05': float(np.mean(f1s)),
        'per_class': per_class,
    }


@torch.no_grad()
def evaluate_ddp(model, loader, device, world_size: int, rank: int):
    model.eval()
    local_probs, local_targets, local_pids = [], [], []
    for x, y, pids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits, _ = model(x, targets=None)
            probs = torch.sigmoid(logits)
        local_probs.append(probs.float().cpu().numpy())
        local_targets.append(y.numpy())
        local_pids.extend(pids)

    probs_np = np.concatenate(local_probs, axis=0) if local_probs else np.zeros((0, 18), dtype=np.float32)
    targets_np = np.concatenate(local_targets, axis=0) if local_targets else np.zeros((0, 18), dtype=np.float32)

    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, (probs_np, targets_np, local_pids))
        if rank != 0:
            return None, None, None
        probs_np = np.concatenate([g[0] for g in gathered], axis=0)
        targets_np = np.concatenate([g[1] for g in gathered], axis=0)
        pids_all = sum([g[2] for g in gathered], [])
    else:
        pids_all = local_pids

    # Deduplicate DistributedSampler padding by patient_id
    seen = {}
    for i, pid in enumerate(pids_all):
        if pid not in seen:
            seen[pid] = i
    keep = sorted(seen.values())
    return targets_np[keep], probs_np[keep], [pids_all[i] for i in keep]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['mean_mil', 'attn_mil', 'local_concept', 'concept_cross_attn'], required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--train-frac', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=2, help='Per-GPU batch size (patients)')
    parser.add_argument('--grad-accum', type=int, default=2)
    parser.add_argument('--num-slices', type=int, default=48)
    parser.add_argument('--backbone-lr', type=float, default=1e-5)
    parser.add_argument('--head-lr', type=float, default=1e-4)
    parser.add_argument('--local-weight', type=float, default=0.1)
    parser.add_argument('--report-align', action='store_true', help='Training-only InfoNCE alignment with Bio_ClinicalBERT report embeddings')
    parser.add_argument('--report-weight', type=float, default=0.1)
    parser.add_argument('--report-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/report_cache.pt'))
    parser.add_argument('--random-queries', action='store_true', help='Ablation: replace Bio_ClinicalBERT queries with fixed random unit vectors')
    parser.add_argument('--eval-only', action='store_true', help='Skip training and evaluate existing best.pt in out-dir')
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--train-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_train_3000.csv'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
    parser.add_argument('--concept-cache', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/concept_cache.pt'))
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()

    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    if world_size > 1:
        dist.init_process_group('nccl')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    set_seed(args.seed + rank)

    all_train_recs, label_cols = load_manifest(args.train_csv, args.data_dir, args.npy_dir, 'train')
    test_recs, _ = load_manifest(args.test_csv, args.data_dir, args.npy_dir, 'test')

    train_recs = [r for r in all_train_recs if r['fold'] != args.fold]
    val_recs = [r for r in all_train_recs if r['fold'] == args.fold]

    if args.train_frac < 1.0:
        rng = random.Random(args.seed)
        indices = list(range(len(train_recs)))
        rng.shuffle(indices)
        keep_n = max(1, int(round(len(train_recs) * args.train_frac)))
        train_recs = [train_recs[i] for i in sorted(indices[:keep_n])]

    y_mat = np.stack([r['labels'] for r in train_recs], axis=0)
    pos = y_mat.sum(axis=0).clip(min=1.0)
    neg = len(train_recs) - pos
    pos_weight = torch.tensor(np.clip(neg / pos, 1.0, 15.0), dtype=torch.float32, device=device)

    queries = None
    if args.arm in ('local_concept', 'concept_cross_attn'):
        cache = torch.load(args.concept_cache, map_location='cpu', weights_only=False)
        queries = cache['queries']
        if args.random_queries:
            gen = torch.Generator().manual_seed(74123)
            queries = F.normalize(torch.randn(queries.shape, generator=gen), dim=-1)

    pid_to_report = None
    if args.report_align:
        rep_cache = torch.load(args.report_cache, map_location='cpu', weights_only=False)
        pid_to_report = rep_cache['pid_to_emb']

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f'[CT-RATE] arm={args.arm} fold={args.fold} frac={args.train_frac} '
              f'train={len(train_recs)} val={len(val_recs)} test={len(test_recs)} world={world_size}', flush=True)

    train_ds = CTRateBagDataset(train_recs, num_slices=args.num_slices, is_train=True)
    val_ds = CTRateBagDataset(val_recs, num_slices=args.num_slices, is_train=False)
    test_ds = CTRateBagDataset(test_recs, num_slices=args.num_slices, is_train=False)

    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None
    test_sampler = DistributedSampler(test_ds, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler,
                              shuffle=(train_sampler is None), num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, sampler=val_sampler,
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, sampler=test_sampler,
                             shuffle=False, num_workers=4, pin_memory=True)

    model = CTRateMIL(
        arm=args.arm, num_classes=len(label_cols),
        queries=queries, pos_weight=pos_weight, local_weight=args.local_weight,
        report_align=args.report_align, report_weight=args.report_weight,
    ).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    raw_model = model.module if isinstance(model, DDP) else model
    backbone_params = list(raw_model.backbone.parameters())
    local_params = list(raw_model.local_concept.parameters()) if hasattr(raw_model, 'local_concept') else []
    local_ids = {id(p) for p in local_params}
    head_params = [
        p for n, p in raw_model.named_parameters()
        if not n.startswith('backbone.') and id(p) not in local_ids and p.requires_grad
    ]
    param_groups = [
        {'params': backbone_params, 'lr': args.backbone_lr},
        {'params': head_params, 'lr': args.head_lr},
    ]
    if local_params:
        param_groups.append({'params': local_params, 'lr': 2e-5})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    warmup_epochs = min(2, max(1, args.epochs // 10))
    warmup_sched = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - warmup_epochs))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
    )
    scaler = torch.amp.GradScaler('cuda')
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -1.0
    best_ckpt = args.out_dir / 'best.pt'

    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            steps = 0

            for step, (x, y, pids) in enumerate(train_loader, 1):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                rep_emb = (
                    torch.stack([pid_to_report[p] for p in pids]).to(device, non_blocking=True)
                    if pid_to_report is not None else None
                )
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits, aux_loss = model(x, targets=y, report_emb=rep_emb)
                    loss = criterion(logits, y) + aux_loss
                    loss_scaled = loss / args.grad_accum
                scaler.scale(loss_scaled).backward()
                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.detach())
                steps += 1
            scheduler.step()

            val_y, val_p, _ = evaluate_ddp(model, val_loader, device, world_size, rank)
            if rank == 0:
                val_m = compute_metrics(val_y, val_p, label_cols)
                print(f'Epoch {epoch:02d}/{args.epochs} | loss={total_loss/max(steps,1):.4f} | '
                      f'val_macro_auc={val_m["macro_auc"]:.4f} | val_mAP={val_m["mean_ap"]:.4f}', flush=True)
                if val_m['macro_auc'] > best_val_auc:
                    best_val_auc = val_m['macro_auc']
                    torch.save({'state_dict': raw_model.state_dict(), 'epoch': epoch, 'val_metrics': val_m}, best_ckpt)

        if world_size > 1:
            dist.barrier()

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt['state_dict'])
    test_y, test_p, test_pids = evaluate_ddp(model, test_loader, device, world_size, rank)

    if rank == 0:
        test_m = compute_metrics(test_y, test_p, label_cols)
        summary = {
            'arm': args.arm,
            'fold': args.fold,
            'train_frac': args.train_frac,
            'best_epoch': ckpt['epoch'],
            'val': ckpt['val_metrics'],
            'test': test_m,
        }
        (args.out_dir / 'metrics.json').write_text(json.dumps(summary, indent=2))
        np.savez_compressed(args.out_dir / 'test_predictions.npz', y_true=test_y, y_prob=test_p, pids=np.array(test_pids))
        print(f'[DONE] {args.arm} | best_epoch={ckpt["epoch"]} | val_auc={ckpt["val_metrics"]["macro_auc"]:.4f} | '
              f'test_macro_auc={test_m["macro_auc"]:.4f} | test_mAP={test_m["mean_ap"]:.4f}', flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
