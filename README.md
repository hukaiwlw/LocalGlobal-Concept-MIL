# Local--Global Concept MIL

Official code repository for:
> **Semantic-Guided Local--Global Multi-Instance Fusion for Label-Efficient 3D Chest CT Diagnosis**  
> Kai Hu (Jiangnan University) and Ruying Zhu (Xin'an Street Community Health Service Center of Xinwu District)

[![arXiv](https://img.shields.io/badge/arXiv-2612.28089-b31b1b.svg)](https://arxiv.org/abs/2612.28089)
[![GitHub](https://img.shields.io/badge/GitHub-hukaiwlw%2FLocalGlobal--Concept--MIL-blue)](https://github.com/hukaiwlw/LocalGlobal-Concept-MIL)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-jikehukai%2FLocalGlobal--Concept--MIL--Artifacts-yellow)](https://huggingface.co/datasets/jikehukai/LocalGlobal-Concept-MIL-Artifacts)
[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-green)](https://hukaiwlw.github.io/LocalGlobal-Concept-MIL/)

---

## Overview

**Local--Global Concept MIL** is a fixed medical text prior-guided local--global visual feature fusion framework built upon frozen `BiomedCLIP` (`ViT-B/16` + `PubMedBERT-256`). Given a 3D chest CT scan formulated as a 2D axial slice-sequence bag ($S$ slices, $14 \times 14 = 196$ spatial patch tokens per slice), the model:
1. Extracts frozen slice-level `[CLS]` embeddings $G_i \in \mathbb{R}^{S \times 512}$ and spatial patch tokens $P_i \in \mathbb{R}^{(S \cdot 196) \times 512}$.
2. Queries $P_i$ with fixed class-specific positive/negative medical concept prompts $(t_c^+, t_c^-)$ using volumetric softmax attention ($q_c^+$, $\tau=0.05$) and dot-product contrast ($\Delta q_c = q_c^+ - q_c^-$).
3. Fuses global priors, local contrast scores, attention-pooled global residuals, and LayerNorm-projected local residuals additively in logit space with zero-initialized residual heads (`145,097` trainable parameters on 18-class CT-RATE).

---

## Repository Structure

```text
LocalGlobal-Concept-MIL/
├── ct_rate/          # CT-RATE (18-class multi-label) feature extraction, training & ablations
├── covid_ct/         # COVID-CT (binary 5-fold CV) download, extraction & evaluation
├── stoic2021/        # STOIC2021 (binary held-out confirmation) download, extraction & CI
├── figures/          # Manuscript figure generation & statistical breakdown scripts
├── requirements.txt
└── LICENSE           # MIT License (code only)
```

---

## Pre-Extracted Feature Caches, Predictions & Checkpoints

Due to dataset licensing and storage constraints, raw CT images are **not** redistributed. Instead, frozen `BiomedCLIP` feature caches (`.pt`, ~400 MB total), patient-level `.npz` predictions, and trained lightweight MIL head checkpoints are hosted on HuggingFace (`CC BY-NC 4.0` for derived artifacts, with attribution to the original dataset authors).

To reproduce all experiments from raw NIfTI/CT volumes, please obtain the original datasets from their official sources:
- **CT-RATE**: [ibrahimhamamci/CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE)
- **COVID-CT & STOIC2021**: [kmin06/CVPR26-3DCTFMCompetition](https://huggingface.co/datasets/kmin06/CVPR26-3DCTFMCompetition)

---

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. CT-RATE (18-Class Multi-Label)
```bash
# Primary 15-run isolated local-branch ablation + bootstrap CIs
python ct_rate/run_ct_rate_isolated_local.py

# Matched-architecture 7-arm component ablation + logit attribution
python ct_rate/run_ct_rate_causal_ablation.py

# Simple probes & multi-scale fusion operator comparison
python ct_rate/run_fusion_operator_ablation.py
```

### 2. COVID-CT (Binary 5-Fold CV)
```bash
python covid_ct/test_covid_ct_zeroshot.py
python covid_ct/run_covid_ct_fewshot.py
```

### 3. STOIC2021 (Retrospective Held-Out Confirmation)
```bash
python stoic2021/run_stoic2021_isolated_ci.py
```

---

## License & Citation

- **Code**: Released under the [MIT License](LICENSE).
- **Derived Feature Caches & Weights**: Released under `CC BY-NC 4.0` in accordance with upstream dataset terms (especially STOIC2021).
