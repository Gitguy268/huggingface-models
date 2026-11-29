"""MLX half of the parity gate: same ids through models/k2-mlx, compare with HF."""
import json, sys, numpy as np, mlx.core as mx
from mlx_lm import load
ref = np.load("runs/parity_hf.npz")
model, tok = load(sys.argv[1] if len(sys.argv) > 1 else "models/k2-mlx")
model.set_dtype(mx.float32)
report = {}
for name in ["short", "long"]:
    ids = mx.array(ref[name + "_ids"])[None]
    lg = np.array(model(ids)[0].astype(mx.float32))[ref[name + "_pos"]]
    hf = ref[name + "_logits"]
    diff = np.abs(lg - hf)
    top1 = float((lg.argmax(-1) == hf.argmax(-1)).mean())
    top5 = float(np.mean([len(set(np.argsort(-a)[:5]) & set(np.argsort(-b)[:5])) / 5 for a, b in zip(lg, hf)]))
    report[name] = dict(tokens=int(ids.shape[1]), max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                        top1_agree=top1, top5_overlap=top5)
report["pass"] = all(r["top1_agree"] >= 0.95 and r["mean_abs"] < 0.05 for r in report.values() if isinstance(r, dict))
json.dump(report, open("runs/parity.json", "w"), indent=2)
print(json.dumps(report, indent=2))
