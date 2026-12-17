"""Generate Fig. 4: Qualitative 14x14 BiomedCLIP concept-attention overlays on positive CT-RATE test slices."""
import argparse
import os
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/root/zhongshan/MIL/CT-RATE')
from build_concept_cache import CT_RATE_CONCEPTS
from extract_biomedclip_features import load_rows
from test_biomedclip_local_zeroshot import encode_patches_biomedclip

CLIP_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073), dtype=torch.float32).view(1, 3, 1, 1)
CLIP_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711), dtype=torch.float32).view(1, 3, 1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hf-endpoint', type=str, default='https://hf-mirror.com')
    parser.add_argument('--npy-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224_npy'))
    parser.add_argument('--npz-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/processed_224'))
    parser.add_argument('--test-csv', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/sampled_test_1304.csv'))
    parser.add_argument('--out-dir', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/latex/figures'))
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ['HF_ENDPOINT'] = args.hf_endpoint

    import open_clip
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_id = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    model, _ = open_clip.create_model_from_pretrained(model_id)
    tokenizer = open_clip.get_tokenizer(model_id)
    model = model.to(device).eval()

    target_concepts = ['Lung nodule', 'Pleural effusion', 'Consolidation', 'Cardiomegaly']
    c_map = {name: (i, pos, neg) for i, (name, pos, neg) in enumerate(CT_RATE_CONCEPTS)}

    with torch.no_grad():
        tokens_pos = tokenizer([c_map[n][1] for n in target_concepts], context_length=256).to(device)
        tokens_neg = tokenizer([c_map[n][2] for n in target_concepts], context_length=256).to(device)
        q_pos = F.normalize(model.encode_text(tokens_pos).float(), dim=-1)  # (4, 512)
        q_neg = F.normalize(model.encode_text(tokens_neg).float(), dim=-1)  # (4, 512)
        q_diff = q_pos - q_neg

    test_recs, _ = load_rows(args.test_csv, args.npy_dir, args.npz_dir, 'test')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.6))
    for col, cname in enumerate(target_concepts):
        c_idx = c_map[cname][0]
        # Scan up to 15 positive patients and pick the slice with highest concept contrast among non-empty chest slices
        pos_recs = [r for r in test_recs if r['labels'][c_idx] > 0.5][:15]
        best_score, best_arr, best_slice, best_w = -1e9, None, 24, None
        for rec in pos_recs:
            p = rec['path']
            arr = np.load(p) if p.endswith('.npy') else np.load(p)['slices']  # (48, 224, 224, 3) uint8
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            x_norm = ((x - CLIP_MEAN) / CLIP_STD).to(device)
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                p_emb = encode_patches_biomedclip(model, x_norm).view(48, 14, 14, 512)
            sim = torch.einsum('shwd,d->shw', p_emb.float(), q_pos[col])
            diff = torch.einsum('shwd,d->shw', p_emb.float(), q_diff[col])
            w_vol = torch.softmax(sim.reshape(-1) / 0.05, dim=0).view(48, 14, 14)  # true volumetric softmax
            for s in range(10, 38):
                if arr[s].std() < 20.0 or arr[s].mean() < 15.0:
                    continue
                w_s = w_vol[s]
                sc = float((w_s * diff[s]).sum().item())
                if sc > best_score:
                    best_score, best_arr, best_slice, best_w = sc, arr[s, :, :, 0], s, w_s

        hm = best_w.unsqueeze(0).unsqueeze(0)
        hm_up = F.interpolate(hm, size=(224, 224), mode='bilinear', align_corners=False).squeeze().cpu().numpy()
        hm_up = (hm_up - hm_up.min()) / (hm_up.max() - hm_up.min() + 1e-8)

        axes[0, col].imshow(best_arr, cmap='gray')
        axes[0, col].set_title(f'{cname}\n(Slice {best_slice + 1}/48)', fontsize=9)
        axes[0, col].axis('off')

        axes[1, col].imshow(best_arr, cmap='gray')
        axes[1, col].imshow(hm_up, cmap='jet', alpha=0.42)
        axes[1, col].set_title('14×14 Concept Attention', fontsize=8.5)
        axes[1, col].axis('off')

    plt.tight_layout()
    fig.savefig(args.out_dir / 'fig4_concept_heatmaps.pdf')
    fig.savefig(args.out_dir / 'fig4_concept_heatmaps.png', dpi=300)
    plt.close(fig)
    print(f'Saved {args.out_dir}/fig4_concept_heatmaps.pdf', flush=True)


if __name__ == '__main__':
    main()
