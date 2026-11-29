"""Turn filtered teacher rows into tokenized SFT examples (tokens, prompt_len).

System 1 rows: prompt(effort none) -> content -> <|ifm|im_end|>
System 2 rows (fusion slice): prompt(effort high) -> think -> </ifm|think> -> content -> <|ifm|im_end|>
Writes data/sft/{train,valid}.jsonl with "tokens" and "offset", plus data/sft/text_*.jsonl for the dataset release.
"""
import argparse, glob, json, os, random, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl
from mlx_lm.utils import load_tokenizer
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default="runs/teacher/*.jsonl")
ap.add_argument("--model", default="models/k2-mlx")
ap.add_argument("--s2-frac", type=float, default=0.15)
ap.add_argument("--max-content", type=int, default=1024)
ap.add_argument("--max-s2", type=int, default=4096)
ap.add_argument("--valid-frac", type=float, default=0.05)
a = ap.parse_args()
rng = random.Random(7)
tok = load_tokenizer(Path(a.model))
pool = {r["id"]: r for r in read_jsonl("data/pool_train.jsonl")}

by_id = defaultdict(list)
for f in sorted(glob.glob(a.teacher)):
    for r in read_jsonl(f):
        if r.get("correct") and not r["truncated"] and r["content"]:
            by_id[r["id"]].append(r)


def render(prompt, effort, think=None, content=None):
    msgs = [{"role": "user", "content": prompt}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
    if content is None:
        return p, None
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "think": think or "", "content": content}],
                                   tokenize=False, add_generation_prompt=False)
    return p, full


ex, stats, texts = [], Counter(), []
ids = list(by_id); rng.shuffle(ids)
for i, id_ in enumerate(ids):
    rows = sorted(by_id[id_], key=lambda r: len(r["content"]))
    best = rows[0]  # shortest verified answer = most System-1-like
    item = pool[id_]
    s2 = rng.random() < a.s2_frac and any(r.get('think') for r in by_id[id_])
    if s2:
        best = min([r for r in by_id[id_] if r.get('think')], key=lambda r: r["n_tokens"])
        p, full = render(item["prompt"], "high", best["think"], best["content"])
    else:
        p, full = render(item["prompt"], "none", "", best["content"])
    assert full.startswith(p), (p[-80:], full[len(p) - 80:len(p) + 40])
    pt = tok.encode(p, add_special_tokens=False)
    ft = tok.encode(full, add_special_tokens=False)
    if ft[:len(pt)] != pt:
        stats["boundary_mismatch"] += 1
        continue
    n_resp = len(ft) - len(pt)
    if (not s2 and n_resp > a.max_content) or (s2 and len(ft) > a.max_s2):
        stats["too_long"] += 1
        continue
    ex.append(dict(id=id_, mode="s2" if s2 else "s1", source=item["source"], tokens=ft, offset=len(pt)))
    texts.append(dict(id=id_, source=item["source"], mode="s2" if s2 else "s1", prompt=item["prompt"],
                      think=best["think"] if s2 else "", content=best["content"]))
    stats[f"{'s2' if s2 else 's1'}_{item['source']}"] += 1

rng.shuffle(ex)
nv = max(8, int(len(ex) * a.valid_frac))
os.makedirs("data/sft", exist_ok=True)
for name, part in [("valid", ex[:nv]), ("train", ex[nv:])]:
    with open(f"data/sft/{name}.jsonl", "w") as f:
        for e in part:
            f.write(json.dumps(e) + "\n")
with open("data/sft/text.jsonl", "w") as f:
    for t in texts:
        f.write(json.dumps(t) + "\n")
print(dict(stats), "train", len(ex) - nv, "valid", nv)
