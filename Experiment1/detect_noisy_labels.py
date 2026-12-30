"""Automatically detect 50 noisy labels with a frozen CLIP ViT-B/32."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


MODEL_ID = 'openai/clip-vit-base-patch32'
MODEL_REVISION = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
PROMPT_TEMPLATE = 'a photo of {label}.'


def write_csv(path, fields, rows):
    # UTF-8 BOM makes Chinese/English CSV files convenient to open in Excel.
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_data(root):
    metadata_path = root / 'experiment_1_infos.json'
    records = json.loads(metadata_path.read_text(encoding='utf-8'))
    if len(records) != 441:
        raise ValueError(f'Expected 441 annotations, got {len(records)}')
    filenames = [record['filename'] for record in records]
    if len(set(filenames)) != len(filenames):
        raise ValueError('Duplicate image filenames in metadata')
    for record in records:
        name = record['filename']
        if not isinstance(name, str) or '/' in name or '\\' in name or name in ('', '.', '..'):
            raise ValueError(f'Unsafe image filename: {name!r}')
        if not isinstance(record['annotation_cls'], str) or not record['annotation_cls'].strip():
            raise ValueError(f'Invalid annotation: {record!r}')
    labels = sorted({record['annotation_cls'] for record in records})
    if len(labels) != 97:
        raise ValueError(f'Expected 97 labels, got {len(labels)}')
    images_dir = root / 'Experiment1_Image'
    missing = [name for name in filenames if not (images_dir / name).is_file()]
    if missing:
        images_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(root / 'Experiment1_Image.zip') as archive:
            for name in missing:
                # Extract only annotation-referenced images; ignore macOS sidecar files.
                (images_dir / name).write_bytes(archive.read('Experiment1_Image/' + name))
        print(f'Extracted {len(missing)} images.', flush=True)
    digest = hashlib.sha256()
    for name in sorted(filenames):
        digest.update(name.encode('utf-8') + b'\0')
        digest.update(hashlib.sha256((images_dir / name).read_bytes()).digest())
    return records, labels, images_dir, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python environment')
    started = time.perf_counter()
    root = args.data_dir.resolve()
    output_dir = (args.output_dir or root / 'results').resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records, labels, images_dir, image_digest = load_data(root)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    options = dict(revision=MODEL_REVISION, local_files_only=args.local_files_only)
    # Avoid Transformers starting an unrelated background weight-format conversion.
    os.environ['DISABLE_SAFETENSORS_CONVERSION'] = 'true'
    print(f'Loading {MODEL_ID} @ {MODEL_REVISION}', flush=True)
    processor = CLIPProcessor.from_pretrained(MODEL_ID, use_fast=False, **options)
    # The pinned official repository revision provides pytorch_model.bin.
    model = CLIPModel.from_pretrained(
        MODEL_ID, use_safetensors=False, attn_implementation='eager', **options
    ).to(device=device, dtype=torch.float32).eval()
    prompts = [PROMPT_TEMPLATE.format(label=label) for label in labels]
    inference_started = time.perf_counter()
    with torch.inference_mode():
        text_inputs = processor(text=prompts, padding=True, return_tensors='pt', truncation=False)
        if text_inputs['input_ids'].shape[1] > model.config.text_config.max_position_embeddings:
            raise ValueError('A category prompt exceeds the model context length')
        text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
        text_features = F.normalize(model.get_text_features(**text_inputs).float(), dim=-1)
        image_features = []
        for offset in range(0, len(records), args.batch_size):
            batch = records[offset:offset + args.batch_size]
            images = []
            for record in batch:
                with Image.open(images_dir / record['filename']) as image:
                    images.append(image.convert('RGB'))
            try:
                inputs = processor(images=images, return_tensors='pt')
                features = model.get_image_features(pixel_values=inputs['pixel_values'].to(device))
                image_features.append(F.normalize(features.float(), dim=-1).cpu())
            finally:
                for image in images:
                    image.close()
            print(f'Processed {min(offset + args.batch_size, len(records))}/{len(records)}', flush=True)
        # Both modalities are L2-normalized. These dot products are cosine similarities.
        image_features = torch.cat(image_features, dim=0)
        scores = (image_features.to(device) @ text_features.T).cpu().numpy()
    inference_seconds = time.perf_counter() - inference_started
    if scores.shape != (441, 97) or not np.isfinite(scores).all():
        raise RuntimeError('Invalid similarity matrix')
    if float(np.abs(scores).max()) > 1.00001:
        raise RuntimeError('Cosine similarity outside expected range')
    label_index = {label: index for index, label in enumerate(labels)}
    original_indices = np.array([label_index[r['annotation_cls']] for r in records])
    original_scores = scores[np.arange(len(records)), original_indices]
    other_scores = scores.copy()
    other_scores[np.arange(len(records)), original_indices] = -np.inf
    alternative_indices = other_scores.argmax(axis=1)
    best_other_scores = other_scores[np.arange(len(records)), alternative_indices]
    margins = best_other_scores - original_scores
    top1_indices = scores.argmax(axis=1)
    ranking = []
    for i, record in enumerate(records):
        ranking.append({
            'filename': record['filename'],
            'original_label': record['annotation_cls'],
            'predicted_label': labels[int(alternative_indices[i])],
            'original_similarity': float(original_scores[i]),
            'alternative_similarity': float(best_other_scores[i]),
            'suspicion_score': float(margins[i]),
            'model_top1_label': labels[int(top1_indices[i])],
        })
    # Deterministic tie-breaking: filename ascending; category ties use sorted labels.
    ranking.sort(key=lambda row: (-row['suspicion_score'], row['filename']))
    for rank, row in enumerate(ranking, 1):
        row['rank'] = rank
        row['selected'] = rank <= 50
    selected = ranking[:50]
    write_csv(output_dir / 'noisy_labels.csv', ['filename', 'predicted_label'],
              ({'filename': row['filename'], 'predicted_label': row['predicted_label']} for row in selected))
    write_csv(output_dir / 'noise_ranking.csv',
              ['rank', 'filename', 'original_label', 'predicted_label', 'original_similarity',
               'alternative_similarity', 'suspicion_score', 'model_top1_label', 'selected'], ranking)
    write_csv(output_dir / 'similarity_scores.csv', ['filename', *labels],
              ({'filename': record['filename'], **{label: float(scores[i, j])
                 for j, label in enumerate(labels)}} for i, record in enumerate(records)))
    summary = {
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'model': MODEL_ID, 'model_revision': MODEL_REVISION,
        'prompt_template': PROMPT_TEMPLATE, 'category_names_modified': False,
        'similarity': 'cosine similarity of float32 L2-normalized embeddings',
        'ranking_rule': 'max similarity excluding original label minus original-label similarity',
        'selection_rule': 'top 50 by descending suspicion_score; filename ascending for ties',
        'correction_rule': 'highest-similarity category excluding the original label',
        'manual_label_changes': False, 'image_count': len(records), 'category_count': len(labels),
        'selected_count': len(selected),
        'positive_margin_count': int((margins > 0).sum()),
        'selected_min_margin': selected[-1]['suspicion_score'],
        'rank_51_margin': ranking[50]['suspicion_score'],
        'device': str(device), 'dtype': 'float32', 'batch_size': args.batch_size,
        'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
        'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else None,
        'peak_cuda_reserved_mib': torch.cuda.max_memory_reserved() / 2**20 if device.type == 'cuda' else None,
        'inference_seconds': inference_seconds,
        'total_seconds_including_model_load': time.perf_counter() - started,
        'metadata_sha256': hashlib.sha256((root / 'experiment_1_infos.json').read_bytes()).hexdigest(),
        'images_content_sha256': image_digest,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions': {name: importlib.metadata.version(name) for name in
                     ['torch', 'numpy', 'transformers', 'Pillow', 'huggingface-hub']},
        'accuracy': None,
        'accuracy_note': 'Ground-truth corrections are unavailable; no accuracy claim is made.',
    }
    (output_dir / 'run_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f'Results saved in {output_dir}', flush=True)


if __name__ == '__main__':
    main()
