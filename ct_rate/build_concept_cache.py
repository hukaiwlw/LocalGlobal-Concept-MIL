"""Build frozen Bio_ClinicalBERT positive/negative concept query cache for CT-RATE 18 labels."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

CT_RATE_CONCEPTS = [
    (
        'Medical material',
        'Chest CT showing medical material, surgical clips, pacemaker, catheter, or prosthetic hardware.',
        'Chest CT with no medical material, no surgical hardware, and no implanted devices.',
    ),
    (
        'Arterial wall calcification',
        'Chest CT showing aortic or arterial wall calcification with hyperdense calcific plaques.',
        'Chest CT with smooth arterial walls and no arterial wall calcification.',
    ),
    (
        'Cardiomegaly',
        'Chest CT showing cardiomegaly with an enlarged cardiac silhouette and increased cardiothoracic ratio.',
        'Chest CT with normal heart size and no cardiomegaly.',
    ),
    (
        'Pericardial effusion',
        'Chest CT showing pericardial effusion with fluid accumulation in the pericardial sac.',
        'Chest CT with no pericardial effusion and a normal pericardium.',
    ),
    (
        'Coronary artery wall calcification',
        'Chest CT showing coronary artery calcification along the left anterior descending or circumflex arteries.',
        'Chest CT with no coronary artery calcification.',
    ),
    (
        'Hiatal hernia',
        'Chest CT showing a hiatal hernia with gastric herniation above the diaphragm into the lower mediastinum.',
        'Chest CT with normal gastroesophageal junction and no hiatal hernia.',
    ),
    (
        'Lymphadenopathy',
        'Chest CT showing mediastinal or hilar lymphadenopathy with enlarged lymph nodes.',
        'Chest CT with normal-sized mediastinal and hilar lymph nodes and no lymphadenopathy.',
    ),
    (
        'Emphysema',
        'Chest CT showing pulmonary emphysema with centrilobular or paraseptal low-attenuation bullae and parenchymal destruction.',
        'Chest CT with normal lung parenchyma and no emphysema.',
    ),
    (
        'Atelectasis',
        'Chest CT showing atelectasis with subsegmental or lobar volume loss and linear parenchymal collapse.',
        'Chest CT with well-aerated lungs and no atelectasis.',
    ),
    (
        'Lung nodule',
        'Chest CT showing pulmonary nodules, focal rounded parenchymal opacities or micronodules.',
        'Chest CT with clear lung fields and no pulmonary nodules.',
    ),
    (
        'Lung opacity',
        'Chest CT showing patchy lung opacity, ground-glass opacity, or airspace infiltrates.',
        'Chest CT with clear lung parenchyma and no abnormal lung opacity.',
    ),
    (
        'Pulmonary fibrotic sequela',
        'Chest CT showing pulmonary fibrotic sequelae with reticular scarring, architectural distortion, and fibrotic bands.',
        'Chest CT with no pulmonary fibrosis or fibrotic scarring.',
    ),
    (
        'Pleural effusion',
        'Chest CT showing pleural effusion with dependent fluid layering in the pleural cavity.',
        'Chest CT with clear pleural spaces and no pleural effusion.',
    ),
    (
        'Mosaic attenuation pattern',
        'Chest CT showing mosaic attenuation pattern with patchy geographic areas of differing lung parenchymal density.',
        'Chest CT with homogeneous lung attenuation and no mosaic attenuation.',
    ),
    (
        'Peribronchial thickening',
        'Chest CT showing peribronchial thickening with thickened bronchial walls and cuffing.',
        'Chest CT with normal thin bronchial walls and no peribronchial thickening.',
    ),
    (
        'Consolidation',
        'Chest CT showing airspace consolidation with dense parenchymal opacification and air bronchograms.',
        'Chest CT with no pulmonary consolidation.',
    ),
    (
        'Bronchiectasis',
        'Chest CT showing bronchiectasis with abnormally dilated thick-walled bronchi failing to taper.',
        'Chest CT with normal bronchial caliber and no bronchiectasis.',
    ),
    (
        'Interlobular septal thickening',
        'Chest CT showing interlobular septal thickening with prominent polygonal reticular lines.',
        'Chest CT with no interlobular septal thickening.',
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-name', type=str, default='emilyalsentzer/Bio_ClinicalBERT')
    parser.add_argument('--out-path', type=Path, default=Path('/home/root/zhongshan/MIL/CT-RATE/concept_cache.pt'))
    parser.add_argument('--local-only', action='store_true', default=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_only)
    encoder = AutoModel.from_pretrained(args.model_name, local_files_only=args.local_only)
    encoder.eval()

    prompts = []
    for _, pos, neg in CT_RATE_CONCEPTS:
        prompts.extend([pos, neg])

    with torch.no_grad():
        tokens = tokenizer(prompts, padding=True, truncation=True, max_length=64, return_tensors='pt')
        out = encoder(**tokens)
        mask = tokens['attention_mask'].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        emb = F.normalize(emb, dim=-1)
        emb = emb - emb.mean(dim=0, keepdim=True)
        emb = F.normalize(emb, dim=-1)
        queries = emb.view(len(CT_RATE_CONCEPTS), 2, -1).contiguous()

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'queries': queries,
            'label_names': [c[0] for c in CT_RATE_CONCEPTS],
            'prompts': CT_RATE_CONCEPTS,
            'model_name': args.model_name,
        },
        args.out_path,
    )
    print(f'Saved concept cache to {args.out_path} with queries shape {tuple(queries.shape)}')


if __name__ == '__main__':
    main()
