"""Download COVID-CT (372 .nii.gz scans + labels/covid.csv) from hf-mirror.com in parallel."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import time
import urllib.request

BASE_URL = 'https://hf-mirror.com/datasets/kmin06/CVPR26-3DCTFMCompetition/resolve/main/'


def download_file(rel_path: str, expected_size: int, out_dir: Path, retries: int = 4):
    dst = out_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 10000 and (not expected_size or dst.stat().st_size == expected_size):
        return 'skip', rel_path
    url = BASE_URL + rel_path
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'covid-ct-dl/1.0'})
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
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/COVID-CT'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    # 1. Download and summarize covid.csv
    st, _ = download_file('COVID-CT/labels/covid.csv', 0, args.out_dir)
    csv_path = args.out_dir / 'COVID-CT/labels/covid.csv'
    with csv_path.open('r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    print(f'covid.csv ({st}): {len(rows)} rows, cols={list(rows[0].keys()) if rows else []}', flush=True)
    by_split = {}
    for r in rows:
        sp = r.get('split', 'all')
        by_split.setdefault(sp, []).append(r)
    for sp, rs in sorted(by_split.items()):
        pos = sum(int(float(r.get('covid', r.get('label', 0)))) for r in rs)
        print(f'  split={sp}: total={len(rs)} pos={pos} neg={len(rs)-pos}', flush=True)

    # 2. Download all 372 CT volumes listed in covid.csv (no Hub API calls needed)
    targets = [(f"COVID-CT/images/{r['case_id']}", 0) for r in rows]
    print(f'Downloading {len(targets)} volumes with {args.workers} workers...', flush=True)

    done, errs = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_file, p, sz, args.out_dir) for p, sz in targets]
        for fut in as_completed(futs):
            status, p = fut.result()
            done += 1
            if status.startswith('err:'):
                errs += 1
                print(f'  [ERR] {p}: {status}', flush=True)
            if done % 10 == 0 or done == len(targets):
                print(f'  Progress: {done}/{len(targets)} (errs={errs})', flush=True)
    print('Download finished.', flush=True)


if __name__ == '__main__':
    main()
