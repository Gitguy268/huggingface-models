#!/bin/bash
# K2-Horizon-4x0.9B-MoE-heretic -> cybersecurity fine-tune (normal + MLX + GGUF + browser).
# Run from Terminal.app, one stage at a time:
#   ./run.sh status        where things stand
#   ./run.sh speedtest     ~10 min: measures speed, sizes the run to 8 h (work/size.json)
#   ./run.sh train         ~8 h: LoRA training (resumable: just run it again)
#   ./run.sh build         ~1 h: fuse, normal model, MLX 8/4-bit, GGUF + checks
#   ./run.sh eval          ~40 min: CyberMetric-500, ARC-Easy, held-out loss: base vs tuned
#   ./run.sh publish       upload everything public to huggingface.co/Lucasgitguy-co
# Already done for you: setup, download, data, mlx-base, check.
cd "$(dirname "$0")"
PY=~/.venvs/k2-cyber/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p work/logs
log() { echo "$(date '+%F %T') $*" | tee -a work/logs/run.log; }

case "${1:-help}" in
  setup)      # venv + pinned llama.cpp converter (internal disk; exFAT can't hold venvs)
    command -v uv >/dev/null || { echo "install uv first: brew install uv"; exit 1; }
    [ -x $PY ] || uv venv --python 3.12 ~/.venvs/k2-cyber
    VIRTUAL_ENV=~/.venvs/k2-cyber uv pip install -r scripts/requirements.txt
    mkdir -p ~/k2-cyber-tools
    [ -d ~/k2-cyber-tools/llama.cpp ] || git clone --depth 1 --branch b12359 https://github.com/ggml-org/llama.cpp ~/k2-cyber-tools/llama.cpp
    [ -x ~/k2-cyber-tools/.venv-gguf/bin/python ] || uv venv --python 3.12 ~/k2-cyber-tools/.venv-gguf
    VIRTUAL_ENV=~/k2-cyber-tools/.venv-gguf uv pip install "numpy~=2.2.6" "sentencepiece>=0.1.98,<0.3.0" \
      "transformers==4.57.6" "protobuf>=4.21.0,<5.0.0" "torch==2.11.0" ~/k2-cyber-tools/llama.cpp/gguf-py
    command -v llama-quantize >/dev/null || brew install llama.cpp
    $PY -c "import mlx_lm, transformers; print('mlx-lm', mlx_lm.__version__, 'transformers', transformers.__version__)" ;;
  preflight)  bash scripts/preflight.sh "${@:2}" ;;
  download)   bash scripts/download.sh && $PY scripts/verify_downloads.py ;;
  data)       $PY scripts/prep_data.py 2>&1 | tee work/logs/prep.log | tail -40 ;;
  mlx-base)   bash scripts/make_mlx_base.sh ;;
  check)      # everything that can be proven before training (no training happens here)
    set -e
    $PY scripts/export_hf.py work/base-mlx work/rt-hf
    $PY scripts/export_hf.py --compare work/base-hf work/rt-hf
    $PY scripts/parity.py work/rt-hf work/base-mlx --layers 6 --dtype float32 --out work/logs/parity_base_fp32_l6.json
    $PY scripts/train.py --dry-run
    $PY scripts/test_pipeline.py
    $PY scripts/export_hf.py work/test-fused-mlx work/test-fused-hf
    $PY scripts/parity.py work/test-fused-hf work/test-fused-mlx --layers 6 --dtype float32 --out work/logs/parity_testfused_fp32_l6.json
    rm -rf work/rt-hf work/test-fused-hf work/test-fused-mlx work/test-adapters
    echo CHECK_DONE ;;
  speedtest)
    bash scripts/preflight.sh || exit 1
    log "speedtest start"
    caffeinate -i $PY scripts/train.py --speedtest 30 --hours "${2:-8}" 2>&1 | tee work/logs/speedtest.log
    cat work/size.json ;;
  train)
    [ -f work/size.json ] || { echo "run ./run.sh speedtest first"; exit 1; }
    bash scripts/preflight.sh "${@:2}" || exit 1
    log "train start"
    for try in 1 2 3; do   # a crash (e.g. a GPU timeout) resumes from the last 200-batch checkpoint
      caffeinate -i $PY scripts/train.py 2>&1 | tee -a work/logs/train.log
      grep -q "TRAIN_DONE\|training already finished" <(tail -3 work/logs/train.log) && { log "train done"; exit 0; }
      log "train stopped (try $try); resuming in 30 s, Ctrl-C to stop"; sleep 30
    done
    echo "training stopped 3 times; see work/logs/train.log"; exit 1 ;;
  status)
    [ -f work/size.json ] && echo "size: $(cat work/size.json | tr -d '\n ')"
    [ -f work/adapters/progress.json ] && echo "progress: $(cat work/adapters/progress.json)"
    [ -f work/logs/metrics.jsonl ] && tail -3 work/logs/metrics.jsonl | cut -c1-220
    grep -h '"val_loss"' work/logs/metrics.jsonl 2>/dev/null | tail -3 | cut -c1-120
    ps -axo pid,etime,command | grep "scripts/train.py" | grep -v grep || echo "(training not running)" ;;
  build)
    bash scripts/preflight.sh --need-gb 40 "${@:2}" || exit 1
    log "build start"; caffeinate -i bash scripts/build.sh 2>&1 | tee work/logs/build.log; log "build end" ;;
  eval)
    bash scripts/preflight.sh "${@:2}" || exit 1
    log "eval start"
    set -e
    caffeinate -i $PY scripts/eval_mcq.py --model work/base-mlx --name base 2>&1 | tee work/logs/eval-base.log
    caffeinate -i $PY scripts/eval_mcq.py --model work/fused-mlx --name tuned 2>&1 | tee work/logs/eval-tuned.log
    for B in 8 4; do
      caffeinate -i $PY scripts/eval_mcq.py --model out/mlx-${B}bit --name mlx-${B}bit --tasks cybermetric,valloss 2>&1 | tee work/logs/eval-mlx-${B}bit.log
    done
    $PY scripts/eval_mcq.py --report; log "eval end" ;;
  publish)
    bash scripts/preflight.sh --need-gb 1 --force || exit 1
    $PY scripts/write_cards.py && $PY scripts/publish.py "${@:2}" ;;
  *) sed -n 2,11p "$0" ;;
esac
