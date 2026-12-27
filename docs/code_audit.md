# Differences between the paper and the published code

Reference: Salman et al., Front. Plant Sci. 16:1522985 (2025); code github.com/salman32140/Vit_MoE, commit 0f83f741.

| # | Paper | Published code | What we did |
|---|---|---|---|
| 1 | Hyper-parameters tuned with Optuna | `run.py` imports `optuna_config`, which is not in the repository; the script cannot run | Rebuilt `src/optuna_config.py` from the best trial in `optuna/optuna_study.json` (#6); values hard-coded in `run.py` kept |
| 2 | Three regularisation losses (entropy, orthogonality, usage) | All three are commented out in `run.py` | Re-enabled (`USE_REGULARIZATION = True`) |
| 3 | Gaussian noise added to features | `noise_level = 0.0` in `model.py` | Left as in the code (no noise), and reported |
| 4 | 10 experts, top-K = 3 | `run.py` builds only `top_k` experts, so top-K selects all of them; the released checkpoint has 10 experts, top_k = 3 | 10 experts, top-3 (`NUM_EXPERTS = 10`) |
| 5 | 28 classes shared with PlantDoc | Model has 38 outputs but `CustomDataset` returns 28-dim one-hot labels; a class outside the 28 gets an all-zero label, which `argmax` maps to class 0 | Train on the 28 shared classes only, 28 outputs |
| 6 | PV_200 built with t-SNE + K-means, then manual selection | PV_200 is not released; `tsne_clustering.py` has no manual step | Rebuilt with the script's logic (sorted files, first image per cluster); the manual step cannot be reproduced |
| 7 | (not discussed) | No data augmentation during training | This is the limitation our improvement targets |

Environment note: `transformers` is pinned to 4.46.3; with 5.x, `ViTModel` no longer has `.encoder` and the authors' code fails.
