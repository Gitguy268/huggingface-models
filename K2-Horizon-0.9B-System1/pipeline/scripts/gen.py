"""Resumable batched generation with mlx-lm's BatchGenerator.

Writes one JSONL row per (id, sample) as soon as it finishes, so a crash or
Ctrl-C loses only in-flight sequences. Used for the teacher run and for eval.

  python scripts/gen.py --items data/eval.jsonl --effort none --max-tokens 2048 --out runs/eval/none-base.jsonl
"""
import argparse, json, os, sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, split_output, require_disk, score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/k2-mlx")
ap.add_argument("--adapter", default=None)
ap.add_argument("--items", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--effort", default="high", choices=["none", "high", "medium", "low"])
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--kinds", default="")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--temp", type=float, default=0.6)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--score", action="store_true", help="score each row as it finishes")
a = ap.parse_args()
require_disk(8)

items = read_jsonl(a.items)
if a.kinds:
    items = [r for r in items if r["kind"] in a.kinds.split(",")]
if a.limit:
    items = items[: a.limit]
done = {(r["id"], r["sample"]) for r in read_jsonl(a.out)}
todo = [(r, s) for r in items for s in range(a.samples) if (r["id"], s) not in done]
print(f"{len(items)} items x {a.samples} samples, {len(todo)} to do", flush=True)
if not todo:
    sys.exit(0)

mx.set_cache_limit(512 * 2**20)
mx.random.seed(a.seed + len(done))
model, tok = load(a.model, adapter_path=a.adapter)
prompts = [tok.encode(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                              add_generation_prompt=True, reasoning_effort=a.effort),
                      add_special_tokens=False) for r, _ in todo]
gen = BatchGenerator(model, stop_tokens=[[t] for t in tok.eos_token_ids],
                     sampler=make_sampler(temp=a.temp, top_p=a.top_p),
                     completion_batch_size=a.batch, prefill_batch_size=min(8, a.batch))
uids = gen.insert(prompts, [a.max_tokens] * len(prompts))
meta = {u: (todo[i], time.time(), len(prompts[i])) for i, u in enumerate(uids)}
toks = {u: [] for u in uids}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fout = open(a.out, "a")
t0, ntok, nfin = time.time(), 0, 0
while responses := gen.next_generated():
    for r in responses:
        if r.finish_reason != "stop":
            toks[r.uid].append(r.token)
            ntok += 1
        if r.finish_reason is None:
            continue
        (item, s), _, plen = meta.pop(r.uid)
        text = tok.decode(toks.pop(r.uid))
        if a.effort == "none":
            think, content, closed = "", text.strip(), True
        else:
            think, content, closed = split_output(text)
        truncated = r.finish_reason == "length" or not closed
        row = dict(id=item["id"], sample=s, source=item["source"], kind=item["kind"], effort=a.effort,
                   n_tokens=len(tok.encode(text, add_special_tokens=False)), prompt_tokens=plen,
                   truncated=truncated, think=think, content=content)
        if a.score:
            row["correct"] = (not truncated) and bool(score(item, content))
        fout.write(json.dumps(row) + "\n"); fout.flush()
        nfin += 1
        if nfin % 10 == 0 or not meta:
            el = time.time() - t0
            print(f"{nfin}/{len(todo)} done, {ntok/el:.0f} tok/s, {el/60:.1f} min, peak {mx.get_peak_memory()/2**30:.1f} GB",
                  flush=True)
gen.close()
