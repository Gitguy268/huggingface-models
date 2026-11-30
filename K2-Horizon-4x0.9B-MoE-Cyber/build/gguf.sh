#!/bin/bash
# HF folder -> GGUF BF16 + imatrix K-quants + checks + browser shards.
#   scripts/gguf.sh out/hf out/gguf K2-Horizon-4x0.9B-MoE-Cyber
# Converter: llama.cpp b12359 (same build as brew llama.cpp 1.0.0); binaries: brew.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${1:-out/hf}; OUT=${2:-out/gguf}; NAME=${3:-K2-Horizon-4x0.9B-MoE-Cyber}
QUANTS=${QUANTS:-"Q8_0 Q6_K Q5_K_M Q4_K_M"}
CONV=~/k2-cyber-tools/llama.cpp/convert_hf_to_gguf.py
GPY=~/k2-cyber-tools/.venv-gguf/bin/python
PY=~/.venvs/k2-cyber/bin/python
mkdir -p "$OUT" "$OUT/browser" work/gguf-tmp
BF16="$OUT/$NAME-BF16.gguf"

# text for imatrix (held-out valid rows) and a separate text for KLD (never-trained tail rows)
$PY - <<'PY'
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("work/base-mlx")
rows = open("data/sft/train.jsonl").readlines()
used = json.load(open("work/size.json"))["rows"] if __import__("os").path.exists("work/size.json") else 0
tail = rows[-150:]
assert used <= len(rows) - 150, "KLD text would overlap training rows"
with open("work/gguf-tmp/kld_text.txt", "w") as f:
    for line in tail:
        f.write(tok.decode(json.loads(line)["tokens"][1:]) + "\n\n")
PY

if [ ! -s "$BF16" ]; then
  echo "== convert -> BF16"
  $GPY "$CONV" "$SRC" --outtype bf16 --outfile "$BF16.part"
  mv "$BF16.part" "$BF16"
fi

if [ ! -s "$OUT/imatrix.gguf" ]; then
  echo "== imatrix (held-out cyber text)"
  llama-imatrix -m "$BF16" -f data/sft/valid_text.txt -o "$OUT/imatrix.gguf" -c 512 -ngl 99 \
    > work/logs/imatrix.log 2>&1 || { tail -20 work/logs/imatrix.log; exit 1; }
fi

echo "== KLD base"
[ -s work/gguf-tmp/base.kld ] || llama-perplexity -m "$BF16" -f work/gguf-tmp/kld_text.txt -c 512 --chunks 40 \
  -ngl 99 --kl-divergence-base work/gguf-tmp/base.kld > work/logs/kld-BF16.log 2>&1

for Q in $QUANTS; do
  F="$OUT/$NAME-$Q.gguf"
  if [ ! -s "$F" ]; then
    echo "== quantize $Q"
    if [ "$Q" = "Q8_0" ]; then
      llama-quantize "$BF16" "$F.part" $Q > work/logs/quant-$Q.log 2>&1
    else
      llama-quantize --imatrix "$OUT/imatrix.gguf" "$BF16" "$F.part" $Q > work/logs/quant-$Q.log 2>&1
    fi
    mv "$F.part" "$F"
  fi
  llama-perplexity -m "$F" -f work/gguf-tmp/kld_text.txt -c 512 --chunks 40 -ngl 99 \
    --kl-divergence-base work/gguf-tmp/base.kld --kl-divergence > work/logs/kld-$Q.log 2>&1
  echo "   $Q $(grep -E 'Mean    KLD|Same top p' work/logs/kld-$Q.log | tr -s ' ' | tr '\n' ' ')"
done

echo "== checks on Q5_K_M"
F="$OUT/$NAME-Q5_K_M.gguf"
PROMPT=$'<|begin_of_text|><|ifm|im_start|>user\nWhat is the difference between an IDS and an IPS?<|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n'
GPU=$(llama-completion -m "$F" -p "$PROMPT" -n 48 --temp 0 -ngl 99 -no-cnv 2>/dev/null)
CPU=$(llama-completion -m "$F" -p "$PROMPT" -n 48 --temp 0 -ngl 0 -no-cnv 2>/dev/null)
echo "   metal: ${GPU:0:300}"
if [ "$GPU" = "$CPU" ]; then echo "   Metal == CPU greedy: OK"; else echo "   WARN Metal and CPU greedy differ (float rounding); cpu: ${CPU:0:300}"; fi
END=$(llama-completion -m "$F" -p "$PROMPT" -n 600 --temp 0 -ngl 99 -no-cnv 2>/dev/null | tail -c 200)
echo "   end of a full answer: ...${END}"

echo "== browser shards (512 MB) for Q5_K_M and Q4_K_M"
for Q in Q5_K_M Q4_K_M; do
  rm -f "$OUT/browser/$NAME-$Q"-0*.gguf
  llama-gguf-split --split --split-max-size 512M "$OUT/$NAME-$Q.gguf" "$OUT/browser/$NAME-$Q" > work/logs/split-$Q.log 2>&1
done
ls -la "$OUT/browser"

echo "== sha256"
( cd "$OUT" && find . -name "*.gguf" ! -name "._*" | sort | xargs shasum -a 256 > SHA256SUMS && cat SHA256SUMS )
echo GGUF_DONE
