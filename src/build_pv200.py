"""Step 4: build the PV_200 subset (200 images per class) on the 28 classes shared with PlantDoc.

Re-implements the authors' tsne_clustering.py:
  VGG16 (ImageNet) features from classifier[:-3]  ->  t-SNE (2D, random_state=42)
  ->  KMeans(200, random_state=42)  ->  first image of each cluster.
Differences (documented): files are sorted (os.listdir order is not deterministic),
features are computed in batches (same values), and the authors' extra manual
selection described in the paper cannot be reproduced.
"""
import argparse
import os
import shutil
import time
import json

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from torchvision import models, transforms

from common import CLASSES_28, normalize_pv_name, list_images


def find_class_dirs(pv_root):
    """Map each of the 28 classes to every PlantVillage folder with that name (all splits)."""
    found = {c: [] for c in CLASSES_28}
    for dirpath, dirs, files in os.walk(pv_root):
        n = normalize_pv_name(os.path.basename(dirpath))
        if n in found and any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
            found[n].append(dirpath)
    return found


def load_valid(paths):
    """Authors' rule: resize to 224x224 and keep only 3-channel images."""
    keep = []
    for p in paths:
        img = np.array(Image.open(p).resize((224, 224)))
        if img.shape == (224, 224, 3):
            keep.append(p)
    return keep


@torch.no_grad()
def vgg_features(paths, vgg, device, bs=64):
    prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats = []
    for i in range(0, len(paths), bs):
        x = torch.stack([prep(Image.open(p).resize((224, 224)).convert('RGB')) for p in paths[i:i + bs]])
        feats.append(vgg(x.to(device)).cpu().numpy())
    return np.concatenate(feats)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pv_root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).to(device)
    vgg.classifier = nn.Sequential(*list(vgg.classifier.children())[:-3])
    vgg.eval()

    found = find_class_dirs(a.pv_root)
    missing = [c for c, d in found.items() if not d]
    if missing:
        raise SystemExit(f'Classes not found in {a.pv_root}: {missing}')

    log = {}
    for c in CLASSES_28:
        t = time.time()
        dst = os.path.join(a.out, c)
        if os.path.isdir(dst) and len(os.listdir(dst)) >= a.n:
            print(f'{c}: already built, skip'); continue
        uniq = {}
        for d in found[c]:
            for p in list_images(d):
                uniq.setdefault(os.path.basename(p), p)  # drop duplicate copies of the same file
        paths = [uniq[k] for k in sorted(uniq)]
        paths = load_valid(paths)
        feats = vgg_features(paths, vgg, device)
        k = min(a.n, len(paths))
        emb = TSNE(n_components=2, random_state=42).fit_transform(feats)
        clusters = KMeans(n_clusters=k, random_state=42, n_init='auto').fit_predict(emb)
        os.makedirs(dst, exist_ok=True)
        chosen = []
        for cl in np.unique(clusters):
            p = paths[np.where(clusters == cl)[0][0]]
            chosen.append(os.path.basename(p))
            shutil.copy(p, os.path.join(dst, os.path.basename(p)))
        log[c] = {'source_images': len(paths), 'selected': len(chosen), 'seconds': round(time.time() - t, 1)}
        print(f'{c}: {len(paths)} -> {len(chosen)}  ({log[c]["seconds"]}s)', flush=True)
    with open(os.path.join(a.out, 'pv200_build_log.json'), 'w') as f:
        json.dump(log, f, indent=2)
    print('DONE')
