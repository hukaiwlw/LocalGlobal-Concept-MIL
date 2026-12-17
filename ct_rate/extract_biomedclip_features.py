"""Extract and cache frozen BiomedCLIP slice embeddings and 18-concept text embeddings."""
import argparse
import csv
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from build_concept_cache import CT_RATE_CONCEPTS

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class SliceBagDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        p = self.records[idx]['path']
        arr = np.load(p) if p.endswith('.npy') else np.load(p)['slices']
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        return x


def load_rows(csv_path: Path, npy_dir: Path, npz_dir: Path, subdir: str):
    meta_cols = {
        'VolumeName', 'PatientID', 'split', 'fold',
        'hf_subfolder_raw', 'hf_subfolder_fixed',
        'NumberofSlices', 'Findings_EN', 'Impressions_EN',
    }
    records = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        label_cols = [c for c in reader.fieldnames if c not in meta_cols]
        for row in reader:
            stem = row['VolumeName'].replace('.nii.gz', '')
            p_npy = npy_dir / subdir / f'{stem}.npy'
            p_npz = npz_dir / subdir / f'{stem}.npz'
            p = p_npy if p_npy.exists() else p_npz
            if not p.exists():
                continue
            records.append({
                'pid': row['PatientID'],
                'fold': int(row['fold']),
                'path': str(p),
                'labels': [float(row[c]) for c in label_cols],
            })
    return records, label_cols


@torch.no_grad()
def extract_split(model, records, device, batch_size=8):
    loader = DataLoader(SliceBagDataset(records), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    feats = []
    for i, x in enumerate(loader):
        b, s, c, h, w = x.shape
        x = x.view(b * s, c, h, w).to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            emb = F.normalize(model.encode_image(x).float(), dim=-1).view(b, s, -1)
        feats.append(emb.half().cpu())
        if (i + 1) % 50 == 0 or (i + 1) == len(loader):
            print(f'  Extracted {min((i + 1) * batch_size, len(records))}/{len(records)} patients', flush=True)
    return torch.cat(feats, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--npz-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--train-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_train_3000.csv'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/biomedclip_cache.pt'))
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ['HF_ENDPOINT'] = args.hf_endpoint

    import open_clip

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    print(f'Loading {model_id} ...', flush=True)
    model, _ = open_clip.create_model_from_pretrained(model_id)
    tokenizer = open_clip.get_tokenizer(model_id)
    model = model.to(device).eval()

    prompts = []
    for _, pos, neg in CT_RATE_CONCEPTS:
        prompts.extend([pos, neg])
    with torch.no_grad():
        tokens = tokenizer(prompts, context_length=256).to(device)
        txt_emb = F.normalize(model.encode_text(tokens).float(), dim=-1).view(len(CT_RATE_CONCEPTS), 2, -1).cpu()

    train_recs, label_cols = load_rows(args.train_csv, args.npy_dir, args.npz_dir, 'train')
    test_recs, _ = load_rows(args.test_csv, args.npy_dir, args.npz_dir, 'test')

    print(f'Extracting train features ({len(train_recs)} patients)...', flush=True)
    train_feats = extract_split(model, train_recs, device, batch_size=args.batch_size)
    print(f'Extracting test features ({len(test_recs)} patients)...', flush=True)
    test_feats = extract_split(model, test_recs, device, batch_size=args.batch_size)

    torch.save(
        {
            'train_feats': train_feats,
            'train_labels': torch.tensor([r['labels'] for r in train_recs], dtype=torch.float32),
            'train_folds': torch.tensor([r['fold'] for r in train_recs], dtype=torch.long),
            'train_pids': [r['pid'] for r in train_recs],
            'test_feats': test_feats,
            'test_labels': torch.tensor([r['labels'] for r in test_recs], dtype=torch.float32),
            'test_pids': [r['pid'] for r in test_recs],
            'text_pos_neg': txt_emb,
            'label_names': label_cols,
        },
        args.out_path,
    )
    mb = args.out_path.stat().st_size / (1024 * 1024)
    print(f'Saved {args.out_path} ({mb:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
