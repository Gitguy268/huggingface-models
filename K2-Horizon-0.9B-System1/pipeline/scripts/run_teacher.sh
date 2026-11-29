#!/bin/bash
# Overnight teacher generation with retry: gen.py resumes per row, so a Metal
# OOM (GPU shared with other jobs) costs only the in-flight sequences.
cd "$(dirname "$0")/.."
PY=/Users/lucasvandeweerd/.venvs/k2-s1/bin/python
run() {  # out items effort maxtok limit
  for try in $(seq 1 50); do
    $PY scripts/gen.py --items "$2" --effort "$3" --max-tokens "$4" --out "$1" --score --batch 8 --limit "$5" && return 0
    echo "RETRY $try after failure ($(date))"; sleep 60
  done
  return 1
}
run runs/teacher/high.jsonl data/teacher_high.jsonl high 8192 2000 || exit 1
run runs/teacher/chat.jsonl data/teacher_chat.jsonl low 4096 500 || exit 1
echo TEACHER_DONE
