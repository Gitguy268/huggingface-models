#!/bin/bash
# After training: fuse -> normal (transformers) -> checks -> MLX 8/4-bit -> GGUF.
#   scripts/build.sh [ADAPTER_DIR]        (default work/adapters; every step skips what exists)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=~/.venvs/k2-cyber/bin/python
AD=${1:-work/adapters}
NAME=K2-Horizon-4x0.9B-MoE-Cyber
FUSED=${FUSED:-work/fused-mlx}
HFOUT=${HFOUT:-out/hf}
step() { echo; echo "=== $* ($(date +%H:%M))"; }

if [ -z "${ALLOW_UNFINISHED:-}" ]; then
  $PY - "$AD" <<'PY'
import json, sys
p = json.load(open(f"{sys.argv[1]}/progress.json"))
if p["micro_batches_done"] < p["of"]:
    sys.exit(f"training is not finished ({p['micro_batches_done']}/{p['of']}); run ./run.sh train first "
             "(or ALLOW_UNFINISHED=1 to build from the last checkpoint)")
print("training finished:", p)
PY
fi

step "1/6 fuse LoRA into the bf16 base"
if [ ! -s "$FUSED/config.json" ]; then
  $PY -m mlx_lm fuse --model work/base-mlx --adapter-path "$AD" --save-path "$FUSED" --trust-remote-code
  cp scripts/k2_horizon_mlx.py chat_template.jinja "$FUSED/"
fi

step "2/6 export to transformers layout"
[ -s "$HFOUT/model.safetensors.index.json" ] || $PY scripts/export_hf.py "$FUSED" "$HFOUT"

step "3/6 parity: transformers code vs MLX (fp32 6 layers, then bf16 whole model)"
$PY scripts/parity.py "$HFOUT" "$FUSED" --layers 6 --dtype float32 --out work/logs/parity_fused_fp32_l6.json 2>&1 | grep -v "Loading weights\|UNEXPECTED\|instantiate" | tail -12
$PY scripts/parity.py "$HFOUT" "$FUSED" --dtype bfloat16 --out work/logs/parity_fused_bf16.json 2>&1 | grep -v "Loading weights\|instantiate" | tail -12

step "4/6 MLX 8-bit and 4-bit"
for B in 8 4; do
  D=out/mlx-${B}bit
  if [ ! -s "$D/config.json" ]; then
    $PY -m mlx_lm convert --hf-path "$FUSED" --mlx-path "$D" -q --q-bits $B --q-group-size 64 --trust-remote-code
    cp scripts/k2_horizon_mlx.py chat_template.jinja "$D/"
  fi
  grep -q '"model_file"' "$D/config.json" || { echo "model_file missing in $D/config.json"; exit 1; }
  echo "-- smoke $D"
  $PY - "$D" <<'PY'
import sys
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
m, t = load(sys.argv[1], trust_remote_code=True)
p = t._tokenizer.apply_chat_template([{"role": "user", "content": "What is a firewall? One sentence."}],
                                     tokenize=False, add_generation_prompt=True)
out = generate(m, t, p, max_tokens=80, sampler=make_sampler(temp=0.0))
print(repr(out))
assert len(out.strip()) > 10, "empty generation"
assert "<|ifm|im_end|>" not in out and "<|begin_of_text|>" not in out, "generation ran past the end token (eos list)"
assert 64019 in t.eos_token_ids, t.eos_token_ids
PY
done

step "5/6 GGUF"
bash scripts/gguf.sh "$HFOUT" out/gguf "$NAME"

step "6/6 tidy"
dot_clean -m out 2>/dev/null || true
find out -name "._*" -delete 2>/dev/null || true
du -sh out/* | cat
echo BUILD_DONE
