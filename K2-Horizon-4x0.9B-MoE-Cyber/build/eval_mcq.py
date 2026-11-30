"""Evaluate an MLX model folder (base, fused, or quantized) in no-think mode.

  python scripts/eval_mcq.py --model work/base-mlx  --name base
  python scripts/eval_mcq.py --model work/fused-mlx --name tuned
  python scripts/eval_mcq.py --model out/mlx-4bit   --name mlx-4bit --tasks valloss
  python scripts/eval_mcq.py --report               # work/eval/*.json -> out/report.json + out/report.md

Multiple choice is scored by the next-token log-probability of each option letter right after
"Answer:" in the assistant turn (same prompt for every model). valloss = mean answer-token NLL on
data/sft/valid.jsonl (the 200 held-out rows).
"""
import argparse, glob, json, math, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--name")
ap.add_argument("--tasks", default="cybermetric,arc,valloss,samples")
ap.add_argument("--limit", type=int, default=500)
ap.add_argument("--report", action="store_true")
a = ap.parse_args()
os.makedirs("work/eval", exist_ok=True)

SAMPLE_PROMPTS = [
    "What is the difference between an IDS and an IPS?",
    "Explain how Kerberoasting works and how a blue team can detect it.",
    "Write a short incident response checklist for a suspected ransomware infection on one laptop.",
    "What does the CVSS vector AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H mean?",
    "How do I harden SSH on a public Linux server?",
    "Explain the MITRE ATT&CK technique T1566 (Phishing) and give two mitigations.",
    "What is a SQL injection and how do prepared statements prevent it?",
    "Give me an nmap command to find open web ports on 10.0.0.0/24 in my own lab.",
    "Summarise what a SOC tier 1 analyst does during a shift.",
    "What is the capital of France?",
]


def report():
    rows = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob("work/eval/*.json"))}
    os.makedirs("out", exist_ok=True)
    json.dump(rows, open("out/report.json", "w"), indent=2)
    names = [n for n in ["base", "tuned", "mlx-8bit", "mlx-4bit"] if n in rows] + \
            [n for n in rows if n not in ("base", "tuned", "mlx-8bit", "mlx-4bit")]
    fmt = lambda v, p: "–" if v is None else f"{v:.{p}f}"
    lines = ["| Model | CyberMetric-500 acc | ARC-Easy acc | Held-out answer loss |", "|---|---|---|---|"]
    for n in names:
        r = rows[n]
        lines.append(f"| {n} | {fmt(r.get('cybermetric', {}).get('acc'), 3)} | {fmt(r.get('arc', {}).get('acc'), 3)}"
                     f" | {fmt(r.get('valloss', {}).get('loss'), 4)} |")
    open("out/report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if a.report:
    report(); raise SystemExit

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from mlx_lm import load
from mlx_lm.generate import generate
from mlx_lm.sample_utils import make_sampler

model, tok = load(a.model, trust_remote_code=True)
hf_tok = tok._tokenizer
out_path = f"work/eval/{a.name}.json"
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
res["model"] = a.model


def prompt_ids(user, prefill=""):
    text = hf_tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                      add_generation_prompt=True, reasoning_effort="none")
    return hf_tok.encode(text + prefill, add_special_tokens=False)


def letter_ids(letters):
    ids = []
    for L in letters:
        t = hf_tok.encode(" " + L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids


def mcq(items):
    correct = 0
    for q, opts, gold in items:
        letters = [chr(65 + i) for i in range(len(opts))]
        body = "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
        user = (f"Answer the following multiple-choice question.\n\nQuestion: {q}\n{body}\n\n"
                f"Reply with the letter of the correct option ({', '.join(letters)}).")
        ids = prompt_ids(user, "Answer:")
        logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
        pick = int(np.argmax(np.array(logits[mx.array(letter_ids(letters))])))
        correct += letters[pick] == gold
    return {"acc": correct / len(items), "n": len(items)}


t0 = time.time()
tasks = a.tasks.split(",")
if "cybermetric" in tasks:
    qs = json.load(open("data/raw/eval/CyberMetric-500-v1.json"))["questions"][:a.limit]
    items = [(q["question"], [q["answers"][k] for k in sorted(q["answers"])], q["solution"]) for q in qs]
    res["cybermetric"] = mcq(items)
    print("cybermetric", res["cybermetric"], flush=True)
if "arc" in tasks:
    t = pq.read_table("data/raw/eval/ARC-Easy/test-00000-of-00001.parquet").to_pylist()[:a.limit]
    items = []
    for r in t:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        gold = chr(65 + labels.index(r["answerKey"]))
        items.append((r["question"], texts, gold))
    res["arc"] = mcq(items)
    print("arc", res["arc"], flush=True)
if "valloss" in tasks:
    tot, n = 0.0, 0
    for line in open("data/sft/valid.jsonl"):
        r = json.loads(line)
        ids, off = r["tokens"], r["offset"]
        x = mx.array([ids[:-1]])
        lp = model(x)[0].astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        tgt = mx.array(ids[1:])
        nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        nll = nll[off - 1:]
        tot += float(nll.sum()); n += int(nll.size)
    res["valloss"] = {"loss": tot / n, "ppl": math.exp(tot / n), "tokens": n}
    print("valloss", res["valloss"], flush=True)
if "samples" in tasks:
    sampler = make_sampler(temp=0.0)
    out = []
    for p in SAMPLE_PROMPTS:
        text = hf_tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                          add_generation_prompt=True, reasoning_effort="none")
        ans = generate(model, tok, text, max_tokens=400, sampler=sampler)
        out.append({"prompt": p, "answer": ans.split("<|ifm|im_end|>")[0].strip()})
    res["samples"] = out
    print("samples done", flush=True)
res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open(out_path, "w"), indent=2)
print("wrote", out_path)
