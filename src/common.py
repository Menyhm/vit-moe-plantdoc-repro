"""Shared helpers: class list, PlantVillage name mapping, dataset, metrics.

The 28-class order is copied from the authors' m_dataset.py (CustomDataset.class_names)
so that label indices are identical to the released checkpoints.
"""
import os
import re
import json
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             average_precision_score, confusion_matrix)

CLASSES_28 = [
    'tomato_septoria_leaf_spot', 'apple_cedar_apple_rust', 'cherry_healthy', 'corn_common_rust',
    'tomato_leaf_mold', 'apple_apple_scab', 'tomato_spider_mites_two_spotted_spider_mite',
    'pepper_bell_bacterial_spot', 'potato_late_blight', 'peach_healthy', 'raspberry_healthy',
    'potato_early_blight', 'pepper_bell_healthy', 'corn_cercospora_leaf_spot_gray_leaf_spot',
    'grape_healthy', 'corn_northern_leaf_blight', 'apple_healthy', 'tomato_tomato_mosaic_virus',
    'blueberry_healthy', 'tomato_bacterial_spot', 'tomato_late_blight',
    'tomato_tomato_yellow_leaf_curl_virus', 'tomato_healthy', 'soybean_healthy',
    'strawberry_healthy', 'tomato_early_blight', 'squash_powdery_mildew', 'grape_black_rot']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_28)}
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_pv_name(name):
    """'Corn_(maize)___Common_rust_' -> 'corn_common_rust' (matches CLASSES_28 names)."""
    n = name.lower().replace('(maize)', '').replace('(including_sour)', '')
    return re.sub(r'[^a-z0-9]+', '_', n).strip('_')


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMG_EXT))


def folder_samples(root):
    """root/<class_name>/*.jpg -> [(path, label)] for the 28 classes only (sorted, deterministic)."""
    samples = []
    for c in CLASSES_28:
        d = os.path.join(root, c)
        if not os.path.isdir(d):
            print(f"[warn] missing class folder: {d}")
            continue
        samples += [(p, CLASS_TO_IDX[c]) for p in list_images(d)]
    return samples


class LeafDataset(Dataset):
    """Same preprocessing as the authors (ViT AutoImageProcessor), plus an optional
    PIL transform applied BEFORE the processor (used only for the augmentation run)."""

    def __init__(self, samples, processor, pil_transform=None):
        self.samples = samples
        self.processor = processor
        self.pil_transform = pil_transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert('RGB')
        if self.pil_transform is not None:
            img = self.pil_transform(img)
        px = self.processor(img, return_tensors='pt')['pixel_values'][0]
        return px, label


@torch.no_grad()
def predict(model, loader, device):
    """Returns (probs [N, n_out], labels [N]). The authors' MoE already outputs probabilities."""
    model.eval()
    model.addNoise = False
    all_p, all_y = [], []
    for x, y in loader:
        out, _, _ = model(x.to(device))
        all_p.append(out.float().cpu())
        all_y.append(y)
    return torch.cat(all_p).numpy(), torch.cat(all_y).numpy()


def compute_metrics(probs, labels, n_classes=28):
    preds = probs.argmax(1)
    scores = probs[:, :n_classes]
    present = [c for c in range(n_classes) if (labels == c).any()]
    ap = [average_precision_score((labels == c).astype(int), scores[:, c]) for c in present]
    return {
        'n_images': int(len(labels)),
        'accuracy': float(accuracy_score(labels, preds)),
        'macro_f1': float(f1_score(labels, preds, labels=list(range(n_classes)), average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(labels, preds, average='weighted', zero_division=0)),
        'macro_precision': float(precision_score(labels, preds, labels=list(range(n_classes)), average='macro', zero_division=0)),
        'macro_recall': float(recall_score(labels, preds, labels=list(range(n_classes)), average='macro', zero_division=0)),
        'auprc_macro_ovr': float(np.mean(ap)),
        'n_preds_outside_28': int((preds >= n_classes).sum()),
    }


def save_results(out_dir, name, probs, labels, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    m = compute_metrics(probs, labels)
    if extra:
        m.update(extra)
    with open(os.path.join(out_dir, f'{name}_metrics.json'), 'w') as f:
        json.dump(m, f, indent=2)
    np.save(os.path.join(out_dir, f'{name}_probs.npy'), probs)
    np.save(os.path.join(out_dir, f'{name}_labels.npy'), labels)
    preds = np.minimum(probs.argmax(1), 28)  # 28 = "outside the 28 classes"
    cm = confusion_matrix(labels, preds, labels=list(range(29)))
    np.savetxt(os.path.join(out_dir, f'{name}_confusion.csv'), cm, fmt='%d', delimiter=',')
    return m
