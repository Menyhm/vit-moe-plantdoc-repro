"""Step 7: collect every logged result into one table + figures (no number is typed by hand)."""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import CLASSES_28

PAPER = {'paper_ViT-MoE_PV200_to_PlantDoc (Table 4)': {'accuracy': 0.68, 'weighted_f1': 0.65}}
COLS = ['accuracy', 'macro_f1', 'weighted_f1', 'auprc_macro_ovr', 'macro_precision', 'macro_recall',
        'best_epoch', 'train_minutes', 'n_images', 'n_preds_outside_28']


def per_class_f1(conf):
    cm = conf[:28, :28]
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(conf[:, :28].sum(0), 1)
    rec = tp / np.maximum(conf[:28].sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    a = ap.parse_args()
    fig_dir = os.path.join(a.results, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    rows = {}
    for f in sorted(glob.glob(os.path.join(a.results, '**', '*_metrics.json'), recursive=True)):
        m = json.load(open(f))
        name = m.get('run') or os.path.basename(f).replace('_metrics.json', '')
        rows[name] = {k: m.get(k) for k in COLS}
    table = pd.DataFrame(rows).T
    for k, v in PAPER.items():
        table.loc[k, list(v)] = list(v.values())
    table = table[COLS]
    table.to_csv(os.path.join(a.results, 'results_table.csv'))
    print(table.to_string(float_format=lambda x: f'{x:.4f}'))

    # mean +- std over seeds for each method (when several seeds exist)
    runs = [r for r in rows if '_seed' in r]
    if runs:
        df = table.loc[runs, ['accuracy', 'macro_f1', 'auprc_macro_ovr']].astype(float)
        df['method'] = [r.split('_seed')[0] for r in runs]
        agg = df.groupby('method').agg(['mean', 'std', 'count'])
        agg.to_csv(os.path.join(a.results, 'results_mean_std.csv'))
        print('\nMean / std over seeds:\n', agg.to_string(float_format=lambda x: f'{x:.4f}'))

    # training curves
    logs = sorted(glob.glob(os.path.join(a.results, '*', 'train_log.csv')))
    if logs:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for f in logs:
            d = pd.read_csv(f)
            n = os.path.basename(os.path.dirname(f))
            ax[0].plot(d.epoch, d.train_loss, label=n)
            ax[1].plot(d.epoch, d.val_acc, label=n)
        ax[0].set(title='Training loss', xlabel='epoch')
        ax[1].set(title='Validation accuracy (PlantVillage val split)', xlabel='epoch')
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, 'training_curves.png'), dpi=150)

    # confusion matrices + per-class F1
    pcf = {}
    for f in sorted(glob.glob(os.path.join(a.results, '**', '*_confusion.csv'), recursive=True)):
        conf = np.loadtxt(f, delimiter=',', dtype=int)
        n = os.path.basename(os.path.dirname(f)) if 'plantdoc_test' in f else os.path.basename(f).replace('_confusion.csv', '')
        pcf[n] = per_class_f1(conf)
        fig, ax = plt.subplots(figsize=(11, 10))
        ax.imshow(conf[:28, :29], cmap='Blues')
        ax.set_xticks(range(29)); ax.set_xticklabels(CLASSES_28 + ['other'], rotation=90, fontsize=6)
        ax.set_yticks(range(28)); ax.set_yticklabels(CLASSES_28, fontsize=6)
        for i in range(28):
            for j in range(29):
                if conf[i, j]:
                    ax.text(j, i, conf[i, j], ha='center', va='center', fontsize=5)
        ax.set(xlabel='Predicted', ylabel='True', title=f'PlantDoc confusion matrix: {n}')
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f'confusion_{n}.png'), dpi=150)
        plt.close(fig)
    if pcf:
        pc = pd.DataFrame(pcf, index=CLASSES_28)
        pc['n_test_images'] = np.loadtxt(f, delimiter=',', dtype=int)[:28].sum(1)
        pc.to_csv(os.path.join(a.results, 'per_class_f1.csv'))
        print('\nPer-class F1 on PlantDoc:\n', pc.to_string(float_format=lambda x: f'{x:.2f}'))
    print('\nSaved: results_table.csv, per_class_f1.csv, figures/')
