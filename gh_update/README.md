# Reproducing and improving ViT-MoE for field crop disease diagnosis

BRIDGE-AI mini-project, Master 2 SPI, ISSAT Sousse. Team: Amani Hammadi, Yosr Boukadida.

We reproduce the main experiment of **Salman, Muhammad & Han, "Plant disease classification in the wild using vision transformers and mixture of experts", Frontiers in Plant Science 16:1522985 (2025), doi:10.3389/fpls.2025.1522985**: train on lab images (PlantVillage subset PV_200), test on field images (PlantDoc). We then test one targeted change: **photometric data augmentation** during training.

- Authors' code: https://github.com/salman32140/Vit_MoE (commit `0f83f741c572cadc815a16efb0d0cc0dfc8b5f55`)
- Differences found between the paper and the published code: [`docs/code_audit.md`](docs/code_audit.md)

## Repository layout

```
src/                  our code
  common.py           28-class list (authors' order), dataset, metrics
  optuna_config.py    rebuilt config (missing from the authors' repo)
  eval_released.py    evaluates the authors' released checkpoints   -> reproduction by evaluation
  build_pv200.py      rebuilds PV_200 (VGG16 + t-SNE + K-means)      -> data
  train.py            trains ViT-MoE; --augment none = BASELINE, --augment color = OUR CHANGE
  summarize.py        builds every table and figure from the logged files
scripts/run_all.sh    exact commands for every reported number
notebooks/            the same pipeline as a Kaggle notebook
results/              raw logs, metrics (JSON), confusion matrices, tables, figures
docs/code_audit.md    paper vs code
```

The baseline and our modification share every line of code except one flag, `--augment`.

## Data

| Dataset | Use | Source | Licence | Size used |
|---|---|---|---|---|
| PlantVillage (Hughes & Salathé, 2015) | training source | https://www.kaggle.com/datasets/mohitsingh1804/plantvillage | see the Kaggle dataset page | 38,542 images in the 28 classes shared with PlantDoc |
| PV_200 (rebuilt by us) | training + validation | built by `src/build_pv200.py` | derived from PlantVillage | 28 classes x 200 = 5,600 images |
| PlantDoc (Singh et al., 2020), cleaned by the authors | test only | `plantDoc/` folder of the authors' repository | see github.com/pratikkayal/PlantDoc-Dataset | 2,532 images, 28 classes |

**Splits.** PV_200 is split 80/20 into train (4,480) and validation (1,120) with a seeded permutation (`torch.Generator().manual_seed(seed)`); the baseline and our method use the identical split for a given seed. The validation split selects the best epoch. **Every test number is on the full PlantDoc set (2,532 images)**, never seen during training or model selection.

## Installation

Tested on Kaggle (Python 3.13, 2 x Tesla T4 16 GB). A GPU with at least 12 GB is needed for training.

```bash
git clone <this repository> && cd vit-moe-plantdoc-repro
pip install -r requirements.txt
git clone https://github.com/salman32140/Vit_MoE.git && git -C Vit_MoE checkout 0f83f741c572cadc815a16efb0d0cc0dfc8b5f55
```

## Reproducing every number

```bash
bash scripts/run_all.sh /path/to/plantvillage 42 43 44
```

or step by step:

| Step | Command | Output |
|---|---|---|
| Released checkpoints on PlantDoc | `python src/eval_released.py --ckpt checkpoints/released_reg.pt --name released_reg --authors_dir Vit_MoE --plantdoc Vit_MoE/plantDoc --out results/released` | `results/released/released_reg_metrics.json` |
| Build PV_200 | `python src/build_pv200.py --pv_root /path/to/plantvillage --out data/PV_200` | `data/PV_200/`, `results/logs/build_pv200.log` |
| Baseline, seed 42 | `cd src && python train.py --seed 42 --augment none --authors_dir ../Vit_MoE --pv200 ../data/PV_200 --plantdoc ../Vit_MoE/plantDoc --out ../results` | `results/none_seed42/` |
| Our change, seed 42 | same command with `--augment color` | `results/color_seed42/` |
| Tables and figures | `cd src && python summarize.py --results ../results` | `results/results_table.csv`, `results_mean_std.csv`, `per_class_f1.csv`, `figures/` |

**Seeds:** 42, 43, 44 (the same three for both methods). **Training budget:** 45 epochs, batch 32, identical optimisers and learning rates (`src/optuna_config.py`).

## Results

All numbers below are read from files in `results/`. Metrics: accuracy, macro-F1, macro AUPRC (one-vs-rest), on PlantDoc (2,532 images).

### 1. Reproduction by evaluation of the released checkpoints

Source: `results/released/*_metrics.json`.

| Model | Accuracy | Macro-F1 | AUPRC | Paper (Table 4) |
|---|---|---|---|---|
| Released, with regularisation | 0.6754 | 0.5908 | 0.6614 | Acc 0.68, P 0.67, R 0.64, F1 0.65 |
| Released, without regularisation | 0.6062 | 0.5115 | 0.5748 | not reported |

The accuracy gap is -0.5 point (0.2 point against the authors' own notebook, 67.77%). The paper's recall equals our macro recall (0.641); its F1 (0.65) equals the harmonic mean of its precision and recall, not the mean of per-class F1.

### 2. Retraining: baseline vs photometric augmentation

Source: `results/results_table.csv` and `results/results_mean_std.csv` (generated by `summarize.py`).

**Budget used for this comparison: 15 epochs, seed 42, for both methods** (the authors use 45 epochs; reduced because of the compute time available).

| Method | Accuracy | Macro-F1 | AUPRC | Best epoch (PV val) |
|---|---|---|---|---|
| Baseline (`--augment none`) | 0.3539 | 0.3264 | 0.3707 | 11 |
| Photometric augmentation (`--augment color`) | **0.4309** | **0.3805** | **0.4066** | 12 |

Augmentation gains +7.7 points of accuracy, +5.4 of macro-F1 and +3.6 of AUPRC on PlantDoc. Both models reach about 97% on the PlantVillage validation split, so the lab-to-field gap dominates. The retrained baseline is far below the released checkpoint (67.5%): reduced budget (15 vs 45 epochs), PV_200 rebuilt without the authors' manual selection, and reconstructed configuration. With a single seed, the gain is not separated from run-to-run variance. Per-class F1: `results/per_class_f1.csv`; figures: `results/figures/`.

To run the full protocol: `bash scripts/run_all.sh /path/to/plantvillage 42 43 44` (45 epochs by default).

## Authors' code and modifications

We do not modify the authors' `model.py`. `src/train.py` follows their `run.py` (optimisers, learning rates, losses, frozen layers, 80/20 split, best-validation checkpoint), with the corrections listed in `docs/code_audit.md`.

## Citation

Salman, Z., Muhammad, A., & Han, D. (2025). Plant disease classification in the wild using vision transformers and mixture of experts. Frontiers in Plant Science, 16, 1522985. https://doi.org/10.3389/fpls.2025.1522985
