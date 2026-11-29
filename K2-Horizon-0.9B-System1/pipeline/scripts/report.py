"""Summarize eval JSONL files: accuracy per source, median output tokens, truncation rate."""
import glob, json, statistics, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl
files = sys.argv[1:] or sorted(glob.glob("runs/eval/*.jsonl"))
srcs = ["gsm8k", "math500", "humaneval+", "ifeval", "chat"]
rows = {}
print(f"{'run':24}" + "".join(f"{s:>12}" for s in srcs) + f"{'med tok':>9}{'trunc%':>8}{'n':>5}")
for f in files:
    R = read_jsonl(f)
    name = os.path.basename(f)[:-6]
    acc = {}
    for s in srcs:
        rs = [r for r in R if r["source"] == s]
        acc[s] = (100 * sum(r.get("correct", False) for r in rs) / len(rs)) if rs else None
    med = statistics.median(r["n_tokens"] for r in R) if R else 0
    tr = 100 * sum(r["truncated"] for r in R) / max(1, len(R))
    rows[name] = dict(acc=acc, median_tokens=med, truncated_pct=tr, n=len(R))
    print(f"{name:24}" + "".join(f"{acc[s]:12.1f}" if acc[s] is not None else f"{'-':>12}" for s in srcs)
          + f"{med:9.0f}{tr:8.1f}{len(R):5d}")
json.dump(rows, open("runs/eval_summary.json", "w"), indent=2)
