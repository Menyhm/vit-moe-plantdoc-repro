"""Rebuilt optuna_config.py (missing from the authors' repository; imported by their run.py).

Values from optuna/optuna_study.json, best trial (#6, val acc 53.35):
entropy, orthogonal, usage weights, gating LR, backbone LR, epochs.
Values hard-coded in run.py are kept as in run.py (batch 32, expert LR 1e-3, hidden 512, input 768).
Experts: 10 in total, top-K = 3 (paper Sec. 5.1, and confirmed by the released checkpoint:
n_experts=10, top_k=3). Note: the published run.py builds only top_k experts.
"""
BATCH_SIZE = 32
INPUT_DIM = 768
HIDDEN_DIM = 128 * 4
EXPERT_LEARNING_RATE = 1e-3

NUM_EXPERTS = 10
BEST_NUM_EXPERTS = 3   # top-K
BEST_NUM_EPOCH = 45
BEST_ENTROPY_VAL = 0.1292450397
BEST_ORTHOGONAL_VAL = 0.0012302601
BEST_USAGE_VAL = 0.0236854522
BEST_GATING_VAL = 8.24654e-05
BEST_LEARNING_RATE_VAL = 5.5839e-06

USE_REGULARIZATION = True
