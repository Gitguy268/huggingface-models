#!/bin/bash
# After Heretic: save trial N, build the 4-expert top-1 MoE with the edit transplanted,
# then run the checks.  Usage: scripts/finish.sh N   (N = --trial-index from status.sh)
set -e
cd "$(dirname "$0")/.."
N="${1:?usage: scripts/finish.sh TRIAL_INDEX}"
PY=~/heretic-lfm3/.venv/bin/python
pgrep -f "bin/heretic" >/dev/null && { echo "heretic still running; wait or stop it first"; exit 1; }
# A finished run reloads the settings stored in the checkpoint (CLI flags are ignored),
# so write the chosen trial and the save action into the checkpoint itself.
$PY -c "
import json,optuna,sys
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
s=optuna.load_study(study_name='heretic',storage=JournalStorage(JournalFileBackend('checkpoints/src--main.jsonl')))
c=json.loads(s.user_attrs['settings']); c.update(trial_index=int(sys.argv[1]),model_action='save',export_strategy='merge')
s.set_user_attr('settings',json.dumps(c))" "$N"
yes y | head -50 | ~/heretic-lfm3/.venv/bin/heretic --save-directory=out/main-heretic
cd scripts
$PY build_moe.py --src ../src --experts main rl_code2 rl_if rl_stem --top-k 1 --router hidden \
  --heretic ../out/main-heretic --out ../out/K2-Horizon-4x0.9B-MoE-heretic
$PY check_moe.py ../out/K2-Horizon-4x0.9B-MoE-heretic --prefix "</ifm|think>
"
echo "Done: ~/k2-horizon-moe/out/K2-Horizon-4x0.9B-MoE-heretic"
