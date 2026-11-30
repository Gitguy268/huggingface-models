#!/bin/bash
# Checks before heavy steps. Usage: scripts/preflight.sh [--force] [--need-gb N]
cd "$(dirname "$0")/.."
FORCE=0; NEED=20
while [ $# -gt 0 ]; do case "$1" in --force) FORCE=1;; --need-gb) NEED=$2; shift;; esac; shift; done
fail=0
ok()   { echo "  ok    $*"; }
bad()  { echo "  FAIL  $*"; fail=1; }
warn() { echo "  warn  $*"; }

[ -d /Volumes/Untitled ] && ok "Untitled drive mounted" || bad "Untitled drive not mounted"
[ -x ~/.venvs/k2-cyber/bin/python ] && ok "venv ~/.venvs/k2-cyber" || bad "venv missing: run ./run.sh setup"

U=$(~/.venvs/k2-cyber/bin/hf auth whoami 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | sed -nE 's/^ *user[:=] *//p' | head -1)
[ "$U" = "Lucasgitguy-co" ] && ok "hf login: $U" || bad "hf login is '${U:-none}', expected Lucasgitguy-co (run: ~/.venvs/k2-cyber/bin/hf auth login)"

if ~/.venvs/k2-cyber/bin/python - <<'PY' 2>/dev/null
from huggingface_hub import get_hf_file_metadata, hf_hub_url
for repo, f in [("Voidreaper2026/cybersec-master-dataset", "cybersec_master.jsonl"),
                ("Vyber07/cyber-security", "CyberSec-Dataset_escaped.jsonl")]:
    get_hf_file_metadata(hf_hub_url(repo, f, repo_type="dataset"))
PY
then ok "access to both gated datasets"; else bad "no access to a gated dataset: open both dataset pages on huggingface.co and accept the terms"; fi

free_u=$(df -g /Volumes/Untitled 2>/dev/null | awk 'NR==2{print $4}')
free_m=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
[ "${free_u:-0}" -ge "$NEED" ] && ok "Untitled free ${free_u} GB" || bad "Untitled has ${free_u:-0} GB free, need $NEED GB"
[ "${free_m:-0}" -ge 10 ] && ok "Mac free ${free_m} GB" || bad "Mac disk has ${free_m} GB free, need 10 GB"

others=$(ps -axo pid=,command= | grep -E "mlx_lm|train\.py|eval_mcq|llama-(server|cli|imatrix|quantize|perplexity|completion)|turbo-kev|xiaomi-ocr|ming-post|lfm3-fable|heretic" \
        | grep -v -E "grep|preflight" | grep -v "$$" || true)
if [ -n "$others" ]; then
  if [ $FORCE = 1 ]; then warn "other ML jobs running (ignored with --force):"; else bad "other ML jobs are using the GPU/memory (stop them, or add --force):"; fi
  echo "$others" | cut -c1-150 | sed 's/^/          /'
else ok "no other ML jobs"; fi

pmset -g batt | grep -q "AC Power" && ok "on power" || warn "on battery: plug in the charger for long runs"
exit $fail
