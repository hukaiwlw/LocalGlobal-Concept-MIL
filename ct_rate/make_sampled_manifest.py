"""Build deduplicated, multi-label stratified CT-RATE manifests.

Selects 1 volume per unique patient:
- Training: 3,000 stratified patients from train, split into 5 stratified folds (0..4).
- Held-out Test: all 1,304 unique patients from official validation.

Uses only Python standard library so it runs in any environment.
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def patient_id_from_vol(vol_name: str) -> str:
    parts = vol_name.replace('.nii.gz', '').split('_')
    return f'{parts[0]}_{parts[1]}'


def hf_subfolders(vol_name: str, split: str):
    parts = vol_name.replace('.nii.gz', '').split('_')
    dir2 = f'{parts[0]}_{parts[1]}'
    dir1 = f'{dir2}_{parts[2]}'
    raw_dir = 'train' if split == 'train' else 'valid'
    fixed_dir = 'train_fixed' if split == 'train' else 'valid_fixed'
    return (
        f'dataset/{raw_dir}/{dir2}/{dir1}',
        f'dataset/{fixed_dir}/{dir2}/{dir1}',
    )


def load_split(base_dir: Path, split: str, min_slices: int = 32):
    if split == 'train':
        lbl_file = base_dir / 'train_predicted_labels.csv'
        rep_file = base_dir / 'train_reports.csv'
        meta_file = base_dir / 'train_metadata.csv'
    else:
        lbl_file = base_dir / 'valid_predicted_labels.csv'
        rep_file = base_dir / 'validation_reports.csv'
        meta_file = base_dir / 'validation_metadata.csv'

    reports = {}
    with rep_file.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            reports[row['VolumeName']] = row

    slices_map = {}
    with meta_file.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                slices_map[row['VolumeName']] = int(float(row['NumberofSlices']))
            except (ValueError, KeyError):
                slices_map[row['VolumeName']] = 0

    by_patient = defaultdict(list)
    with lbl_file.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        label_cols = [c for c in reader.fieldnames if c != 'VolumeName']
        for row in reader:
            vol = row['VolumeName']
            nslices = slices_map.get(vol, 0)
            rep = reports.get(vol, {})
            findings = (rep.get('Findings_EN') or '').strip()
            impressions = (rep.get('Impressions_EN') or '').strip()
            if nslices < min_slices or (not findings and not impressions):
                continue
            pid = patient_id_from_vol(vol)
            by_patient[pid].append({
                'VolumeName': vol,
                'PatientID': pid,
                'NumberofSlices': nslices,
                'Findings_EN': findings,
                'Impressions_EN': impressions,
                'labels': [int(float(row[c])) for c in label_cols],
            })

    deduped = []
    for pid in sorted(by_patient.keys()):
        cands = sorted(
            by_patient[pid],
            key=lambda x: (0 if x['VolumeName'].endswith('_a_1.nii.gz') else 1, x['VolumeName']),
        )
        deduped.append(cands[0])
    return deduped, label_cols


def iterative_stratify_groups(items, n_labels: int, group_ratios, seed: int = 1024):
    """Assign each item to one of len(group_ratios) groups via multi-label iterative stratification."""
    rng = random.Random(seed)
    n_items = len(items)
    n_groups = len(group_ratios)
    total_target = [r * n_items for r in group_ratios]

    label_counts = [sum(it['labels'][j] for it in items) for j in range(n_labels)]
    desired = [[label_counts[j] * r for j in range(n_labels)] for r in group_ratios]
    remaining_cap = list(total_target)

    unassigned = set(range(n_items))
    assignments = [-1] * n_items

    while unassigned:
        # Find label with smallest positive remaining count (>0)
        rem_label_counts = defaultdict(list)
        for idx in unassigned:
            for j, val in enumerate(items[idx]['labels']):
                if val == 1:
                    rem_label_counts[j].append(idx)

        if rem_label_counts:
            rarest_j = min(rem_label_counts.keys(), key=lambda j: (len(rem_label_counts[j]), j))
            cand_indices = rem_label_counts[rarest_j]
            rng.shuffle(cand_indices)
            for idx in cand_indices:
                if idx not in unassigned:
                    continue
                best_g = max(
                    range(n_groups),
                    key=lambda g: (desired[g][rarest_j], remaining_cap[g], rng.random()),
                )
                assignments[idx] = best_g
                unassigned.remove(idx)
                remaining_cap[best_g] -= 1
                for j, val in enumerate(items[idx]['labels']):
                    if val == 1:
                        desired[best_g][j] -= 1
        else:
            # Remaining items have all-zero labels
            rem = list(unassigned)
            rng.shuffle(rem)
            for idx in rem:
                best_g = max(range(n_groups), key=lambda g: (remaining_cap[g], rng.random()))
                assignments[idx] = best_g
                unassigned.remove(idx)
                remaining_cap[best_g] -= 1

    return assignments


def write_manifest(path: Path, items, label_cols, split: str, folds=None):
    fields = [
        'VolumeName', 'PatientID', 'split', 'fold',
        'hf_subfolder_raw', 'hf_subfolder_fixed',
        'NumberofSlices', 'Findings_EN', 'Impressions_EN',
    ] + label_cols
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, it in enumerate(items):
            raw_sub, fixed_sub = hf_subfolders(it['VolumeName'], 'train' if split != 'test' else 'valid')
            row = {
                'VolumeName': it['VolumeName'],
                'PatientID': it['PatientID'],
                'split': split,
                'fold': folds[i] if folds is not None else -1,
                'hf_subfolder_raw': raw_sub,
                'hf_subfolder_fixed': fixed_sub,
                'NumberofSlices': it['NumberofSlices'],
                'Findings_EN': it['Findings_EN'],
                'Impressions_EN': it['Impressions_EN'],
            }
            for col, val in zip(label_cols, it['labels']):
                row[col] = val
            w.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE'))
    parser.add_argument('--train-n', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=1024)
    args = parser.parse_args()

    train_all, label_cols = load_split(args.data_dir, 'train')
    valid_all, _ = load_split(args.data_dir, 'valid')
    n_labels = len(label_cols)

    ratio = args.train_n / len(train_all)
    groups = iterative_stratify_groups(train_all, n_labels, [ratio, 1.0 - ratio], seed=args.seed)
    sampled_train = [it for it, g in zip(train_all, groups) if g == 0]
    folds = iterative_stratify_groups(sampled_train, n_labels, [0.2] * 5, seed=args.seed + 1)

    train_out = args.data_dir / f'sampled_train_{len(sampled_train)}.csv'
    test_out = args.data_dir / f'sampled_test_{len(valid_all)}.csv'
    write_manifest(train_out, sampled_train, label_cols, split='train', folds=folds)
    write_manifest(test_out, valid_all, label_cols, split='test', folds=None)

    lines = [
        '# CT-RATE 分层抽样汇总',
        '',
        f'- 原始训练独立患者数（满足切片>=32且有报告）：{len(train_all)}',
        f'- 抽样训练独立患者数：{len(sampled_train)}（5折分层：每折约 {len(sampled_train)//5} 人）',
        f'- 官方验证（作为 Held-out Test）独立患者数：{len(valid_all)}',
        '',
        '| 标签 | 全量Train (%) | 抽样Train (%) | 官方Test (%) |',
        '|---|---:|---:|---:|',
    ]
    for j, col in enumerate(label_cols):
        p_full = sum(it['labels'][j] for it in train_all) / len(train_all) * 100
        p_samp = sum(it['labels'][j] for it in sampled_train) / len(sampled_train) * 100
        p_test = sum(it['labels'][j] for it in valid_all) / len(valid_all) * 100
        lines.append(f'| {col} | {p_full:.2f}% | {p_samp:.2f}% | {p_test:.2f}% |')

    summary_path = args.data_dir / 'sampling_summary.md'
    summary_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Wrote {train_out} ({len(sampled_train)} rows)')
    print(f'Wrote {test_out} ({len(valid_all)} rows)')
    print(f'Wrote {summary_path}')


if __name__ == '__main__':
    main()
