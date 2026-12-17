"""Download and optionally preprocess sampled CT-RATE volumes from Hugging Face.

Uses Python standard-library urllib + ProxyHandler directly (avoiding huggingface_hub/httpx2
proxy/auth issues). Reads token from $hf_API_KEY (or $HF_TOKEN).

Examples:
  # 1. Test downloading 1 volume first:
  python download_ct_rate.py --manifest sampled_test_1304.csv --test-one

  # 2. Download & convert to 48x224x224x3 uint8 .npz in batches of 50 (deleting .nii.gz after each batch):
  python download_ct_rate.py --manifest sampled_train_3000.csv --preprocess --batch-size 50
"""
import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def get_hf_token():
    for key in ('hf_API_KEY', 'HF_TOKEN'):
        val = (os.environ.get(key) or '').strip().strip('"').strip("'")
        if val:
            return val, key
    raise RuntimeError(
        'Missing Hugging Face token. Please export hf_API_KEY (or HF_TOKEN) in your environment.'
    )


def build_opener(proxy_url: str):
    handlers = []
    if proxy_url:
        handlers.append(urllib.request.ProxyHandler({'http': proxy_url, 'https': proxy_url}))
    return urllib.request.build_opener(*handlers)


def verify_auth(opener, token: str, retries: int = 5):
    req = urllib.request.Request(
        'https://huggingface.co/api/whoami-v2',
        headers={'Authorization': f'Bearer {token}', 'User-Agent': 'ct-rate-downloader/1.0'},
    )
    for attempt in range(1, retries + 1):
        try:
            with opener.open(req, timeout=30) as resp:
                info = json.loads(resp.read().decode('utf-8'))
            print(f'[AUTH] Logged in as HF user: {info.get("name")}', flush=True)
            return
        except Exception as e:
            if attempt == retries:
                raise
            print(f'  [Retry whoami {attempt}/{retries}] {type(e).__name__}: {e}', flush=True)
            time.sleep(2 * attempt)


def window_to_uint8(arr, low: float, high: float):
    import numpy as np

    clipped = np.clip(arr, low, high)
    scaled = (clipped - low) / (high - low) * 255.0
    return scaled.astype(np.uint8)


def convert_nifti_to_npz(nifti_path: Path, out_npz: Path, num_slices: int = 48, size: int = 224):
    import numpy as np
    from PIL import Image

    try:
        import SimpleITK as sitk

        img = sitk.ReadImage(str(nifti_path))
        vol = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, H, W)
    except ImportError:
        import nibabel as nib

        nii = nib.load(str(nifti_path))
        data = nii.get_fdata().astype(np.float32)  # (H, W, Z)
        vol = np.transpose(data, (2, 0, 1))

    z_total = vol.shape[0]
    indices = np.linspace(0, z_total - 1, num_slices, dtype=int)
    sampled = vol[indices]  # (S, H, W)

    r = window_to_uint8(sampled, -1000.0, 400.0)   # Lung window
    g = window_to_uint8(sampled, -160.0, 240.0)    # Mediastinal window
    b = window_to_uint8(sampled, -1000.0, 1000.0)  # Wide window
    rgb = np.stack([r, g, b], axis=-1)             # (S, H, W, 3)

    resized = np.empty((num_slices, size, size, 3), dtype=np.uint8)
    for i in range(num_slices):
        pil_img = Image.fromarray(rgb[i], mode='RGB').resize((size, size), Image.BILINEAR)
        resized[i] = np.asarray(pil_img, dtype=np.uint8)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, slices=resized)


def download_volume(opener, repo_id: str, token: str, row: dict, raw_dir: Path, use_fixed: bool = True, retries: int = 5) -> Path:
    vol_name = row['VolumeName']
    out_path = raw_dir / vol_name
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    subfolders = [row['hf_subfolder_fixed'], row['hf_subfolder_raw']] if use_fixed else [row['hf_subfolder_raw']]
    tmp_path = raw_dir / f'{vol_name}.part'
    last_err = None

    for sub in subfolders:
        url = f'https://huggingface.co/datasets/{repo_id}/resolve/main/{sub}/{vol_name}'
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={'Authorization': f'Bearer {token}', 'User-Agent': 'ct-rate-downloader/1.0'},
                )
                with opener.open(req, timeout=120) as resp, tmp_path.open('wb') as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp_path.replace(out_path)
                return out_path
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 404:
                    break  # Try next subfolder (e.g. raw instead of fixed)
                if attempt < retries:
                    print(f'  [Retry {attempt}/{retries}] {vol_name} ({sub}): HTTP {e.code}', flush=True)
                    time.sleep(2 * attempt)
            except Exception as e:
                last_err = e
                if attempt < retries:
                    print(f'  [Retry {attempt}/{retries}] {vol_name} ({sub}): {type(e).__name__}', flush=True)
                    time.sleep(2 * attempt)
        tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f'Failed to download {vol_name}: {last_err}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--raw-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/raw_tmp'))
    parser.add_argument('--proxy', type=str, default='http://127.0.0.1:7890')
    parser.add_argument('--repo-id', type=str, default='ibrahimhamamci/CT-RATE')
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--num-slices', type=int, default=48)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--preprocess', action='store_true', help='Convert to 224x224 .npz and delete raw .nii.gz')
    parser.add_argument('--test-one', action='store_true', help='Download only the first volume to test proxy/token')
    parser.add_argument('--no-fixed', action='store_true', help='Use raw train/valid instead of train_fixed/valid_fixed')
    args = parser.parse_args()

    token, token_src = get_hf_token()
    opener = build_opener(args.proxy)
    print(f'[AUTH] Using {token_src} (len={len(token)}, prefix={token[:6]}...) via proxy={args.proxy}', flush=True)
    verify_auth(opener, token)

    with args.manifest.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    if args.test_one:
        rows = rows[:1]
        print(f'[TEST-ONE] Downloading {rows[0]["VolumeName"]} ...', flush=True)

    args.raw_dir.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        for row in batch:
            vol_name = row['VolumeName']
            stem = vol_name.replace('.nii.gz', '')
            out_npz = args.out_dir / row['split'] / f'{stem}.npz'
            if args.preprocess and out_npz.exists():
                continue

            nifti_path = download_volume(
                opener, args.repo_id, token, row, args.raw_dir, use_fixed=not args.no_fixed
            )
            size_mb = nifti_path.stat().st_size / (1024 * 1024)
            print(f'Downloaded {nifti_path} ({size_mb:.1f} MB)', flush=True)

            if args.preprocess:
                convert_nifti_to_npz(nifti_path, out_npz, num_slices=args.num_slices, size=args.size)
                npz_mb = out_npz.stat().st_size / (1024 * 1024)
                print(f'  -> Saved {out_npz} ({npz_mb:.2f} MB)', flush=True)
                nifti_path.unlink(missing_ok=True)

        if args.test_one:
            print('[TEST-ONE] Success!')
            break


if __name__ == '__main__':
    main()
