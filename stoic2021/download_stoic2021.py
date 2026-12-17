"""Download STOIC2021 (400 held-out val + 400 stratified train .nii.gz scans) from hf-mirror.com."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import random
import time
import urllib.request

BASE_URL = 'https://hf-mirror.com/datasets/kmin06/CVPR26-3DCTFMCompetition/resolve/main/'


def download_file(rel_path: str, out_dir: Path, retries: int = 4):
    dst = out_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 10000:
        return 'skip', rel_path
    url = BASE_URL + rel_path
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'stoic-dl/1.0'})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            tmp = dst.with_suffix(dst.suffix + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(dst)
            return 'ok', rel_path
        except Exception as e:
            if attempt == retries:
                return f'err:{e}', rel_path
            time.sleep(2 * attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/STOIC2021'))
    parser.add_argument('--max-train', type=int, default=400)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1024)
    args = parser.parse_args()

    st, _ = download_file('stoic2021/labels/covid.csv', args.out_dir)
    csv_path = args.out_dir / 'stoic2021/labels/covid.csv'
    with csv_path.open('r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    print(f'covid.csv ({st}): {len(rows)} rows, cols={list(rows[0].keys()) if rows else []}', flush=True)

    tr_rows = [r for r in rows if r['split'] == 'train']
    va_rows = [r for r in rows if r['split'] == 'val']
    print(f'  published train={len(tr_rows)} | val={len(va_rows)}', flush=True)

    # Stratified sample of max_train from train + ALL 400 val
    rng = random.Random(args.seed)
    tr_pos = [r for r in tr_rows if int(float(r['covid'])) == 1]
    tr_neg = [r for r in tr_rows if int(float(r['covid'])) == 0]
    rng.shuffle(tr_pos)
    rng.shuffle(tr_neg)
    if args.max_train < len(tr_rows):
        n_pos = int(round(args.max_train * len(tr_pos) / len(tr_rows)))
        n_neg = args.max_train - n_pos
        sel_tr = tr_pos[:n_pos] + tr_neg[:n_neg]
    else:
        sel_tr = tr_rows

    selected = sel_tr + va_rows
    # Save exact manifest for reproducibility
    man_path = args.out_dir / 'selected_manifest.csv'
    with man_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(selected)

    targets = []
    for r in selected:
        cid = r['case_id'] if str(r['case_id']).endswith('.nii.gz') else f"{r['case_id']}.nii.gz"
        targets.append(f'stoic2021/images/{cid}')

    print(f'Downloading {len(targets)} volumes ({len(sel_tr)} train + {len(va_rows)} val) with {args.workers} workers...', flush=True)
    done, errs = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_file, p, args.out_dir) for p in targets]
        for fut in as_completed(futs):
            status, p = fut.result()
            done += 1
            if status.startswith('err:'):
                errs += 1
                print(f'  [ERR] {p}: {status}', flush=True)
            if done % 25 == 0 or done == len(targets):
                print(f'  Progress: {done}/{len(targets)} (errs={errs})', flush=True)
    print('Download finished.', flush=True)


if __name__ == '__main__':
    main()
