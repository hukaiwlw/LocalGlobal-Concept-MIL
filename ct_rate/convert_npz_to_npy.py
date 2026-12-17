"""Convert compressed .npz slice bags to uncompressed .npy for fast DataLoader I/O."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np


def convert_one(args):
    src, dst, delete_npz = args
    if dst.exists() and dst.stat().st_size > 0:
        return 'skipped'
    dst.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src) as data:
        arr = data['slices']
    tmp = dst.with_suffix('.tmp.npy')
    np.save(tmp, arr)
    tmp.replace(dst)
    if delete_npz:
        src.unlink(missing_ok=True)
    return 'converted'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--dst-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--delete-npz', action='store_true')
    args = parser.parse_args()

    tasks = []
    for split in ('test', 'train'):
        src_split = args.src_dir / split
        if not src_split.exists():
            continue
        for src in sorted(src_split.glob('*.npz')):
            dst = args.dst_dir / split / f'{src.stem}.npy'
            tasks.append((src, dst, args.delete_npz))

    print(f'Found {len(tasks)} .npz files to convert using {args.workers} workers...', flush=True)
    counts = {'converted': 0, 'skipped': 0}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(convert_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            counts[res] += 1
            if i % 500 == 0 or i == len(tasks):
                print(f'Progress: {i}/{len(tasks)} (converted={counts["converted"]}, skipped={counts["skipped"]})', flush=True)


if __name__ == '__main__':
    main()
