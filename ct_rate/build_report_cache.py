"""Pre-encode CT-RATE training radiology reports (Findings_EN + Impressions_EN) with frozen Bio_ClinicalBERT."""
import argparse
import csv
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_train_3000.csv'))
    parser.add_argument('--model-name', type=str, default='emilyalsentzer/Bio_ClinicalBERT')
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/report_cache.pt'))
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()

    pids, texts = [], []
    with args.train_csv.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            pids.append(row['PatientID'])
            text = f"Findings: {row['Findings_EN']} Impression: {row['Impressions_EN']}".strip()
            texts.append(text)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.model_name, local_files_only=True).to(device)
    encoder.eval()

    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), args.batch_size):
            batch = texts[i:i + args.batch_size]
            tokens = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors='pt').to(device)
            out = encoder(**tokens)
            mask = tokens['attention_mask'].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            embs.append(F.normalize(emb, dim=-1).cpu())

    all_embs = torch.cat(embs, dim=0)
    all_embs = all_embs - all_embs.mean(dim=0, keepdim=True)
    all_embs = F.normalize(all_embs, dim=-1)

    pid_to_emb = {pid: all_embs[i] for i, pid in enumerate(pids)}
    torch.save({'pid_to_emb': pid_to_emb, 'model_name': args.model_name}, args.out_path)
    print(f'Saved report cache to {args.out_path} ({len(pid_to_emb)} patients, dim={all_embs.shape[1]})')


if __name__ == '__main__':
    main()
