#!/bin/bash
# K2-Horizon-0.9B -> System 1. Run stages in order from Terminal.app:
#   ./run.sh status | stop | teacher | sft | train | eval | report
cd "$(dirname "$0")"
PY=/Users/lucasvandeweerd/.venvs/k2-s1/bin/python
case "${1:-help}" in
  status)   # teacher progress (rows saved so far) and whether the job is alive
    launchctl list | grep k2s1 || echo "teacher job not running"
    tail -1 runs/teacher.log; wc -l runs/teacher/*.jsonl ;;
  stop)     # stop the teacher job; everything generated so far is kept
    launchctl remove k2s1.teacher && echo stopped ;;
  teacher)  # (re)start teacher generation in the background under launchd; resumes
    scripts/launch.sh k2s1.teacher "$PWD/runs/teacher.log" /bin/bash "$PWD/scripts/run_teacher.sh" ;;
  sft)      # build training set from whatever teacher rows exist
    $PY scripts/build_sft.py ;;
  train)    # LoRA (foreground, Ctrl-C keeps the last saved checkpoint)
    caffeinate -i $PY scripts/train_lora.py 2>&1 | tee runs/train.log ;;
  eval)     # 5 modes; each resumes if interrupted
    for args in "none-trained --effort none --max-tokens 2048 --adapter runs/lora --items data/eval.jsonl" \
                "low-base --effort low --max-tokens 4096 --items data/eval_small.jsonl" \
                "high-base --effort high --max-tokens 8192 --items data/eval_small.jsonl" \
                "high-trained --effort high --max-tokens 8192 --adapter runs/lora --items data/eval_small.jsonl"; do
      set -- $args; name=$1; shift
      caffeinate -i $PY scripts/gen.py "$@" --out runs/eval/$name.jsonl --score --batch 8 || exit 1
    done
    $PY scripts/report.py ;;
  report)   $PY scripts/report.py ;;
  *) sed -n 2,3p "$0" ;;
esac
