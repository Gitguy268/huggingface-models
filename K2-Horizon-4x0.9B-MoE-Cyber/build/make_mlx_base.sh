#!/bin/bash
# work/base-hf (HF layout) -> work/base-mlx (mlx-lm layout: experts stacked into switch_mlp).
# The staging folder lives on the internal disk because exFAT can't hold symlinks.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJ=$PWD
PY=~/.venvs/k2-cyber/bin/python
STAGE=~/k2-cyber-tools/stage-base
OUT=${1:-work/base-mlx}
[ -e "$OUT/config.json" ] && { echo "$OUT exists, skipping (delete it to rebuild)"; exit 0; }
rm -rf "$STAGE" "$OUT"; mkdir -p "$STAGE"
for f in work/base-hf/*.safetensors work/base-hf/model.safetensors.index.json work/base-hf/tokenizer.json \
         work/base-hf/tokenizer_config.json work/base-hf/special_tokens_map.json; do
  ln -s "$PROJ/$f" "$STAGE/$(basename "$f")"
done
cp chat_template.jinja scripts/k2_horizon_mlx.py "$STAGE/"
$PY - "$PROJ/work/base-hf/config.json" "$STAGE/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["model_file"] = "k2_horizon_mlx.py"
c["eos_token_id"] = [1, 64019]          # <|endoftext|>, <|ifm|im_end|>
c.pop("auto_map", None)
json.dump(c, open(sys.argv[2], "w"), indent=2)
# mlx-lm lets generation_config.json override config.json's eos list, so it must have both too
g = json.load(open(sys.argv[1].replace("config.json", "generation_config.json")))
g["eos_token_id"] = [1, 64019]
json.dump(g, open(sys.argv[2].replace("config.json", "generation_config.json"), "w"), indent=2)
PY
$PY -m mlx_lm convert --hf-path "$STAGE" --mlx-path "$OUT" --dtype bfloat16 --trust-remote-code
cp scripts/k2_horizon_mlx.py chat_template.jinja "$OUT/"   # make sure both are there
rm -f "$OUT"/modeling_k2_horizon.py "$OUT"/configuration_k2_horizon.py
rm -rf "$STAGE"
echo "wrote $OUT"
