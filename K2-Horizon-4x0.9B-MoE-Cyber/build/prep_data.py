"""Build the SFT set from the two cybersecurity datasets.

Reads only the downloaded JSONL files (plain json.loads, no remote code). Keeps rows whose
format is positively recognised (allow-list), so free-form Security StackExchange posts
(CC BY-SA, mislabelled in the source) and ExploitDB rows (raw exploit code) stay out.

Categories and their share of every prefix of the training order:
  defense  instruction rows written for the "advanced cyber-defense" system prompt
  causal   cybersecurity causal-reasoning rows
  mitre    MITRE ATT&CK technique / software / group explanations
  kev      CISA KEV catalogue questions
  kali     Kali tool command questions
  vulners  "Analyse this security vulnerability" rows (the details are in the prompt)
  cve/osv/ghsa  ID-only advisory cards (kept small: the model can't memorise 1.6M CVEs)

Output: data/sft/train.jsonl, valid.jsonl  ({tokens, offset, cat, src}),
        data/sft/stats.json, data/sft/train_ids.txt, data/sft/valid_text.txt
"""
import argparse, hashlib, json, os, random, re, sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="work/base-mlx")
ap.add_argument("--pool", type=int, default=40000, help="train rows to prepare (training uses a prefix)")
ap.add_argument("--valid", type=int, default=200)
ap.add_argument("--max-tokens", type=int, default=2048)
ap.add_argument("--min-answer", type=int, default=20)
ap.add_argument("--out", default="data/sft")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

WEIGHTS = {"defense": 0.36, "causal": 0.16, "mitre": 0.12, "kev": 0.08, "kali": 0.04,
           "vulners": 0.14, "cve": 0.05, "osv": 0.025, "ghsa": 0.025}
assert abs(sum(WEIGHTS.values()) - 1) < 1e-9

VOID = "data/raw/voidreaper/cybersec_master.jsonl"
VYB = ["data/raw/vyber07/CyberSec-Dataset_escaped.jsonl", "data/raw/vyber07/220426-CyberSec-Dataset_escaped.jsonl"]
EXPLOIT_TYPES = re.compile(r"^Type: (exploitdb|exploitpack|packetstorm|seebug|zdt|metasploit|githubexploit|0daytoday)\b"
                           r"|/ Family: exploit\b", re.M)
MITRE_Q = re.compile(r"^(Explain the MITRE ATT&CK (sub-)?technique|What is the MITRE ATT&CK"
                     r"|What is the (malware|tool|group|campaign|mitigation|software) .+ in MITRE ATT&CK\?"
                     r"|Who is the threat actor)")
KEV_Q = re.compile(r"^(Tell me about CVE-|Can you explain CVE-|CVE-\S+ just came up in|Write a security advisory for"
                   r"|Has CVE-\S+ been used in)")
SE_HINT = re.compile(r"security\.stackexchange\.com|stackexchange\.com|stackoverflow\.com", re.I)


def norm_key(msgs):
    t = " ".join(m["content"] for m in msgs)
    t = re.sub(r"\\+", "", t.lower())
    t = re.sub(r"[^a-z0-9]+", "", t)
    return hashlib.sha1(t.encode()).hexdigest()


def classify_void(r, conv):
    sysv = conv[0]["value"] if conv[0]["from"] == "system" else ""
    src = r.get("source", "")
    human = [t["value"] for t in conv if t["from"] == "human"]
    if not human:
        return None
    h = human[0].lstrip()
    if "exploit" in src.lower().replace("-", "") or "Exploit-DB" in src:
        return None
    if "advanced cyber-defense" in sysv:
        return "defense"
    if "causal reasoning" in sysv:
        return "causal"
    if sysv:
        return None
    if h.startswith("Analyse this security vulnerability:"):
        return None if EXPLOIT_TYPES.search(h) else "vulners"
    if MITRE_Q.match(h):
        return "mitre"
    if src == "CISA-KEV" and KEV_Q.match(h):
        return "kev"
    if src == "kali-tools":
        return "kali"
    if re.match(r"What is (vulnerability )?GHSA-", h):
        return "ghsa"
    if re.match(r"What is vulnerability \S+ affecting|What is vulnerability (OSV|PYSEC|GO|RUSTSEC|DRUPAL|SUSE|openSUSE)-", h):
        return "osv"
    if re.match(r"[^\n]{0,120}\bCVE-\d{4}-\d+", h) and src == "NVD":
        return "cve"
    return None  # free-form (StackExchange and other unverifiable rows)


def to_msgs(conv):
    msgs = []
    for t in conv:
        if t["from"] == "system":
            continue
        role = {"human": "user", "gpt": "assistant"}.get(t["from"])
        if role is None:
            return None
        msgs.append({"role": role, "content": unescape(t["value"]).strip()})
    ok = (msgs and msgs[-1]["role"] == "assistant" and all(m["content"] for m in msgs)
          and all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)))
    return msgs if ok else None


def unescape(s):
    """Vyber07 stores newlines as literal backslash sequences (single or double escaped)."""
    if "\n" in s or "\\" not in s:
        return s
    double = "\\\\n" in s
    s = re.sub(r"\\+n", "\n", s)
    s = re.sub(r"\\+t", "\t", s)
    s = re.sub(r'\\+"', '"', s)
    if double:
        s = s.replace("\\\\", "\\")
    return s


# --- contamination guard: eval questions -------------------------------------------------
def nq(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


evalq = [q["question"] for q in json.load(open("data/raw/eval/CyberMetric-500-v1.json"))["questions"]]
evalq += pq.read_table("data/raw/eval/ARC-Easy/test-00000-of-00001.parquet").column("question").to_pylist()
evalq = [nq(q) for q in evalq if len(nq(q)) >= 30]
probe = {q[:50] for q in evalq}


def contaminated(msgs):
    t = nq(" ".join(m["content"] for m in msgs if m["role"] == "user"))
    return any(q in t for q in probe)


# --- read --------------------------------------------------------------------------------
stats = Counter()
cands = defaultdict(list)
seen = set()
rng_res = random.Random(a.seed + 1)
seen_per_cat = Counter()
need = {c: int((a.pool + a.valid) * w * 1.15) + 50 for c, w in WEIGHTS.items()}
K = {c: 2 * n for c, n in need.items()}  # reservoir size per category (room for later filters)


def keep(cat, item):
    """Reservoir sampling per category, so memory stays small on the 1.8M-row file."""
    seen_per_cat[cat] += 1
    res = cands[cat]
    if len(res) < K[cat]:
        res.append(item)
    else:
        j = rng_res.randrange(seen_per_cat[cat])
        if j < K[cat]:
            res[j] = item

with open(VOID, encoding="utf-8") as f:
    for ln, line in enumerate(f):
        r = json.loads(line)
        conv = r["conversations"]
        stats["void_rows"] += 1
        cat = classify_void(r, conv)
        if cat is None:
            stats["void_skipped"] += 1
            continue
        msgs = to_msgs(conv)
        if msgs is None:
            stats["bad_format"] += 1
            continue
        if SE_HINT.search(" ".join(m["content"] for m in msgs)):
            stats["stackexchange_link"] += 1
            continue
        k = norm_key(msgs)
        if k in seen:
            stats["dup"] += 1
            continue
        seen.add(k)
        keep(cat, (f"voidreaper:{ln}", msgs))

for path in VYB:
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            stats["vyber_rows"] += 1
            sysv, u, asst = r.get("system", ""), r.get("user", ""), r.get("assistant", "")
            if not u.strip() or not asst.strip():
                stats["bad_format"] += 1
                continue
            cat = "causal" if "causal reasoning" in sysv else "defense" if "cyber-defense" in sysv else None
            if cat is None:
                stats["vyber_skipped"] += 1
                continue
            msgs = [{"role": "user", "content": unescape(u).strip()},
                    {"role": "assistant", "content": unescape(asst).strip()}]
            if SE_HINT.search(msgs[0]["content"] + msgs[1]["content"]):
                stats["stackexchange_link"] += 1
                continue
            k = norm_key(msgs)
            if k in seen:
                stats["dup_vyber"] += 1
                continue
            seen.add(k)
            stats["vyber_unique"] += 1
            keep(cat, (f"vyber07:{os.path.basename(path)}:{ln}", msgs))

stats.update({f"unique_{c}": n for c, n in seen_per_cat.items()})
print(dict(stats), flush=True)

# --- sample, render, tokenize --------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(a.model)
rng = random.Random(a.seed)
rendered = defaultdict(list)
for cat, items in cands.items():
    rng.shuffle(items)
    for src, msgs in items:
        if len(rendered[cat]) >= need[cat]:
            break
        if contaminated(msgs):
            stats["contaminated"] += 1
            continue
        conv = [m if m["role"] == "user" else dict(m, think="") for m in msgs]
        p = tok.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        if not full.startswith(p):
            stats["prefix_mismatch"] += 1
            continue
        pt = tok.encode(p, add_special_tokens=False)
        ft = tok.encode(full, add_special_tokens=False)
        if ft[:len(pt)] != pt:
            stats["token_boundary_mismatch"] += 1
            continue
        assert ft[0] == 0 and ft[-1] == 64019, (ft[:2], ft[-2:])
        if any("\n" not in m["content"] and "\\n" in m["content"] for m in msgs if len(m["content"]) > 400):
            stats["still_escaped"] += 1
        if len(ft) > a.max_tokens:
            stats["too_long"] += 1
            continue
        if len(ft) - len(pt) < a.min_answer:
            stats["answer_too_short"] += 1
            continue
        rendered[cat].append({"tokens": ft, "offset": len(pt), "cat": cat, "src": src, "text": full})

# valid: proportional, taken first
valid, train_by = [], {}
for cat, w in WEIGHTS.items():
    nv = max(1, round(a.valid * w))
    valid += rendered[cat][:nv]
    train_by[cat] = rendered[cat][nv:]

# train order: smooth weighted round-robin, so every prefix keeps the mix
order, taken = [], Counter()
active = {c for c in WEIGHTS if train_by[c]}
while len(order) < a.pool and active:
    n = len(order) + 1
    c = max(active, key=lambda c: WEIGHTS[c] * n - taken[c])
    order.append(train_by[c][taken[c]])
    taken[c] += 1
    if taken[c] >= len(train_by[c]):
        active.discard(c)
        stats[f"exhausted_{c}_at"] = len(order)

os.makedirs(a.out, exist_ok=True)
with open(f"{a.out}/train.jsonl", "w") as f, open(f"{a.out}/train_ids.txt", "w") as g:
    for r in order:
        f.write(json.dumps({k: r[k] for k in ("tokens", "offset", "cat", "src")}) + "\n")
        g.write(r["src"] + "\n")
with open(f"{a.out}/valid.jsonl", "w") as f, open(f"{a.out}/valid_text.txt", "w") as g:
    for r in valid:
        f.write(json.dumps({k: r[k] for k in ("tokens", "offset", "cat", "src")}) + "\n")
        g.write(r["text"] + "\n\n")
with open(f"{a.out}/samples.jsonl", "w") as f:  # a few readable rows per category for review
    for cat in WEIGHTS:
        for r in train_by[cat][:3]:
            f.write(json.dumps({"cat": cat, "src": r["src"], "text": r["text"][:3000]}) + "\n")

lens = sorted(len(r["tokens"]) for r in order)
ans = sorted(len(r["tokens"]) - r["offset"] for r in order)
pct = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
summary = {
    "counts": dict(stats),
    "train_rows": len(order), "valid_rows": len(valid),
    "train_by_cat": dict(Counter(r["cat"] for r in order)),
    "first_10k_by_cat": dict(Counter(r["cat"] for r in order[:10000])),
    "tokens_total_p50_p90_p99_max": [pct(lens, .5), pct(lens, .9), pct(lens, .99), lens[-1]],
    "answer_tokens_p50_p90": [pct(ans, .5), pct(ans, .9)],
    "mean_tokens": sum(lens) / len(lens),
    "weights": WEIGHTS,
}
json.dump(summary, open(f"{a.out}/stats.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
