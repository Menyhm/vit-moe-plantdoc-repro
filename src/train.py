"""Steps 5-6: train ViT-MoE on PV_200 (28 classes), select on PV validation, test on PlantDoc.

Follows the authors' run.py (optimisers, learning rates, losses, freezing, 80/20 split,
best-val-accuracy checkpoint). Hyper-parameters come from optuna_config.py, which is
missing from the authors' repository and was rebuilt from optuna/optuna_study.json.

The ONLY difference between baseline and proposed method is --augment:
  none  : authors' preprocessing only (baseline)
  color : + photometric augmentation (brightness / contrast / saturation / hue) on training images
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoImageProcessor

import optuna_config as cfg
from common import (CLASSES_28, folder_samples, LeafDataset, predict, save_results,
                    compute_metrics, seed_everything)


def make_augment(kind):
    if kind == 'none':
        return None
    if kind == 'color':
        return transforms.RandomApply([transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05)], p=0.8)
    raise ValueError(kind)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--augment', choices=['none', 'color'], required=True)
    ap.add_argument('--authors_dir', required=True)
    ap.add_argument('--pv200', required=True)
    ap.add_argument('--plantdoc', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=cfg.BEST_NUM_EPOCH)
    ap.add_argument('--max_batches', type=int, default=0, help='>0 only for a quick smoke test')
    a = ap.parse_args()

    sys.path.insert(0, a.authors_dir)
    from model import Expert, MoE  # authors' code, unchanged

    run_name = f'{a.augment}_seed{a.seed}'
    out = os.path.join(a.out, run_name)
    os.makedirs(out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed_everything(a.seed)

    # ---- data: identical split for baseline and proposed method (depends on seed only) ----
    samples = folder_samples(a.pv200)
    perm = torch.randperm(len(samples), generator=torch.Generator().manual_seed(a.seed)).tolist()
    n_train = int(0.8 * len(samples))
    train_s = [samples[i] for i in perm[:n_train]]
    val_s = [samples[i] for i in perm[n_train:]]
    test_s = folder_samples(a.plantdoc)
    proc = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')

    g = torch.Generator().manual_seed(a.seed)
    wi = lambda w: np.random.seed(a.seed * 100 + w)
    train_dl = DataLoader(LeafDataset(train_s, proc, make_augment(a.augment)), batch_size=cfg.BATCH_SIZE,
                          shuffle=True, num_workers=2, generator=g, worker_init_fn=wi)
    val_dl = DataLoader(LeafDataset(val_s, proc), batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=2)
    test_dl = DataLoader(LeafDataset(test_s, proc), batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=2)
    print(f'train {len(train_s)} | val {len(val_s)} | test(PlantDoc) {len(test_s)}', flush=True)

    # ---- model + optimisers: as in run.py ----
    n_cls = len(CLASSES_28)
    experts = [Expert(cfg.INPUT_DIM, cfg.HIDDEN_DIM, n_cls).to(device) for _ in range(cfg.NUM_EXPERTS)]
    opt_experts = [Adam(e.parameters(), lr=cfg.EXPERT_LEARNING_RATE) for e in experts]
    model = MoE(arr_experts=experts, input_dim=cfg.INPUT_DIM, top_k=cfg.BEST_NUM_EXPERTS).to(device)
    opt_gate = Adam(model.gate.parameters(), lr=cfg.BEST_GATING_VAL)
    opt_bb = Adam(model.vit.vit.encoder.parameters(), lr=cfg.BEST_LEARNING_RATE_VAL)
    for p in model.vit.parameters():
        p.requires_grad = False
    for p in model.vit.vit.encoder.parameters():
        p.requires_grad = True
    criterion = nn.CrossEntropyLoss()
    opts = opt_experts + [opt_gate, opt_bb]

    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump({**vars(a), **{k: getattr(cfg, k) for k in dir(cfg) if k.isupper()},
                   'n_train': len(train_s), 'n_val': len(val_s), 'n_test': len(test_s),
                   'torch': torch.__version__, 'device': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'},
                  f, indent=2)

    log_f = open(os.path.join(out, 'train_log.csv'), 'w', newline='')
    log = csv.writer(log_f)
    log.writerow(['epoch', 'train_loss', 'train_acc', 'val_acc', 'val_macro_f1', 'seconds'])
    best_acc, best_epoch = -1.0, -1
    t0 = time.time()
    for epoch in range(a.epochs):
        te = time.time()
        model.train()
        model.addNoise = True
        tot, n, correct = 0.0, 0, 0
        for b, (x, y) in enumerate(train_dl):
            if a.max_batches and b >= a.max_batches:
                break
            x, y = x.to(device), y.to(device)
            out_p, gate_out, expert_out = model(x)
            target_gate = torch.argmax(expert_out[torch.arange(len(expert_out)), :, y], dim=1)
            loss = criterion(gate_out, target_gate) + criterion(out_p, y)
            if cfg.USE_REGULARIZATION:  # the 3 terms commented out in run.py, re-enabled
                entropy = -torch.sum(gate_out * torch.log(gate_out + 1e-8), dim=1).mean()
                loss = loss - cfg.BEST_ENTROPY_VAL * entropy
                ortho = 0
                for i in range(len(model.experts)):
                    for j in range(i + 1, len(model.experts)):
                        ortho = ortho + torch.norm(model.experts[i].layer1.weight @ model.experts[j].layer1.weight.T, p='fro')
                loss = loss + cfg.BEST_ORTHOGONAL_VAL * ortho
                usage = torch.sum((gate_out.mean(0) - 1 / len(model.experts)) ** 2)
                loss = loss + cfg.BEST_USAGE_VAL * usage
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
            tot += loss.item() * len(y)
            n += len(y)
            correct += (out_p.argmax(1) == y).sum().item()
        vp, vy = predict(model, val_dl, device)
        vm = compute_metrics(vp, vy)
        log.writerow([epoch + 1, round(tot / n, 5), round(correct / n, 5), round(vm['accuracy'], 5),
                      round(vm['macro_f1'], 5), round(time.time() - te, 1)])
        log_f.flush()
        print(f'[{run_name}] epoch {epoch + 1}/{a.epochs} loss {tot / n:.4f} train_acc {correct / n:.4f} '
              f'val_acc {vm["accuracy"]:.4f} ({time.time() - te:.0f}s)', flush=True)
        if vm['accuracy'] > best_acc:
            best_acc, best_epoch = vm['accuracy'], epoch + 1
            torch.save(model.state_dict(), os.path.join(out, 'best.pt'))
    log_f.close()

    # ---- final test on PlantDoc with the best-validation checkpoint ----
    model.load_state_dict(torch.load(os.path.join(out, 'best.pt'), map_location=device))
    tp, ty = predict(model, test_dl, device)
    m = save_results(out, 'plantdoc_test', tp, ty, extra={
        'run': run_name, 'best_epoch': best_epoch, 'best_val_acc': best_acc,
        'train_minutes': round((time.time() - t0) / 60, 1)})
    print(f'[{run_name}] PLANTDOC TEST:', json.dumps(m, indent=2), flush=True)
