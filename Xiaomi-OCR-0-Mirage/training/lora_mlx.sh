#!/bin/sh
# LoRA fine-tune on Apple silicon with mlx-lm.
#
# usage: lora_mlx.sh MODEL DATA_DIR OUT_DIR [ITERS]
# DATA_DIR holds train.jsonl and valid.jsonl, one {"text": ...} or {"messages": [...]} record per line.
# The adapter in OUT_DIR loads with: mlx_lm.generate --model MODEL --adapter-path OUT_DIR
set -eu
model=$1 data=$2 out=$3 iters=${4:-600}
py=${PYTHON:-python3}
"$py" -m mlx_lm lora --model "$model" --train --data "$data" --adapter-path "$out" \
    --iters "$iters" --batch-size "${BATCH:-4}" --num-layers "${LAYERS:-16}" --learning-rate "${LR:-1e-4}" \
    --steps-per-eval 100 --save-every 100 --mask-prompt
"$py" -m mlx_lm lora --model "$model" --adapter-path "$out" --data "$data" --test | tee "$out/test.txt"
