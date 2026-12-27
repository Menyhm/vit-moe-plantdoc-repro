#!/usr/bin/env bash
# Reproduces every number in the README and the article.
# Tested on Kaggle (2 x Tesla T4). Usage: bash scripts/run_all.sh /path/to/plantvillage [SEEDS...]
set -euo pipefail
PV_ROOT=${1:?"path to the PlantVillage folder (Kaggle: /kaggle/input)"}; shift || true
SEEDS=${@:-42 43 44}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
AUTH=$ROOT/Vit_MoE; PD=$AUTH/plantDoc; PV200=$ROOT/data/PV_200; RES=$ROOT/results
mkdir -p "$RES/logs" "$ROOT/checkpoints"

# 0. Authors' code, fixed commit
[ -d "$AUTH" ] || git clone https://github.com/salman32140/Vit_MoE.git "$AUTH"
git -C "$AUTH" checkout 0f83f741c572cadc815a16efb0d0cc0dfc8b5f55

# 1. Released checkpoints on PlantDoc (reproduction by evaluation)
gdown --fuzzy "https://drive.google.com/file/d/1xQgFfu5T71eP2uRoxSbZLD3vgesvahE_/view" -O "$ROOT/checkpoints/released_noreg.pt"
gdown --fuzzy "https://drive.google.com/file/d/1gXmmlYcg8s22g1cJpleySS2LmAXR5aIQ/view" -O "$ROOT/checkpoints/released_reg.pt"
for n in released_noreg released_reg; do
  python "$ROOT/src/eval_released.py" --ckpt "$ROOT/checkpoints/$n.pt" --name $n \
    --authors_dir "$AUTH" --plantdoc "$PD" --out "$RES/released" 2>&1 | tee "$RES/logs/eval_$n.log"
done

# 2. PV_200 on the 28 classes shared with PlantDoc
python "$ROOT/src/build_pv200.py" --pv_root "$PV_ROOT" --out "$PV200" 2>&1 | tee "$RES/logs/build_pv200.log"

# 3. Baseline (none) vs proposed (color): same seeds, split, preprocessing, epochs
for s in $SEEDS; do
  for aug in none color; do
    (cd "$ROOT/src" && python train.py --seed $s --augment $aug --authors_dir "$AUTH" \
      --pv200 "$PV200" --plantdoc "$PD" --out "$RES") > "$RES/logs/train_${aug}_seed${s}.log" 2>&1
  done
done

# 4. Tables and figures
(cd "$ROOT/src" && python summarize.py --results "$RES")
