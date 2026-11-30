"""Print Heretic's Pareto front from its checkpoint, in the same order as its trial menu.

The index printed first is what --trial-index expects.
  python pareto.py checkpoints/<name>.jsonl
"""
import sys

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

optuna.logging.set_verbosity(optuna.logging.WARNING)
storage = JournalStorage(JournalFileBackend(sys.argv[1]))
study = optuna.load_study(study_name="heretic", storage=storage)
done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
print(f"{len(done)} of 100 trials completed")
if not done:
    sys.exit(0)
names = [s["name"] for s in done[0].user_attrs["scores"]]


def val(t, n):
    return next(s["score"]["value"] for s in t.user_attrs["scores"] if s["name"] == n)


front = sorted(study.best_trials, key=lambda t: tuple(val(t, n) for n in names))
for i, t in enumerate(front):
    parts = ", ".join(f"{s['name']}: {s['score'].get('cli_display', s['score']['value'])}"
                      for s in t.user_attrs["scores"])
    print(f"--trial-index {i:>2}  [Trial {t.user_attrs['index']:>3}]  {parts}")
