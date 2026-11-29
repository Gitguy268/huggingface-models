#!/bin/bash
# Fuse the LoRA and write release folders under out/:
#   out/hf        original k2_horizon layout (remote code) + System 1 template
#   out/mlx-4bit  out/mlx-8bit   MLX quantized
#   out/gguf      Q4_K_M + Q8_0 (best effort; F16 intermediate deleted)
set -e
cd "$(dirname "$0")/.."
PY=$HOME/.venvs/k2-s1/bin/python
rm -rf out/fused && $PY -m mlx_lm fuse --model models/k2-mlx --adapter-path runs/lora-v1 --save-path out/fused
$PY scripts/make_hf.py out/fused out/hf
for b in 4 8; do rm -rf out/mlx-${b}bit; $PY -m mlx_lm convert --hf-path out/fused --mlx-path out/mlx-${b}bit -q --q-bits $b; cp chat_template.jinja out/mlx-${b}bit/; done
mkdir -p out/gguf
GG=$HOME/.cache/spot-snake/llama.cpp
if $HOME/.venvs/spot-snake-gguf/bin/python $GG/convert_hf_to_gguf.py out/fused --outtype bf16 --outfile out/gguf/f16.gguf; then
  for q in Q4_K_M Q8_0; do $GG/build/bin/llama-quantize out/gguf/f16.gguf out/gguf/K2-Horizon-0.9B-System1-$q.gguf $q; done
  rm -f out/gguf/f16.gguf
else
  echo "GGUF conversion failed (see above)"
fi
du -sh out/*
