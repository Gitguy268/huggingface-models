"""Write the model cards (README.md) for every output folder from the real result files.

Inputs: out/report.json (eval), work/size.json, work/adapters/adapter_config.json + progress.json,
work/logs/metrics.jsonl, data/sft/stats.json, work/logs/parity_*.json, work/logs/kld-*.log, out/gguf/*.gguf.
Outputs: out/hf/README.md, out/mlx-8bit/README.md, out/mlx-4bit/README.md, out/gguf/README.md,
web/README.md (Space config), web/models.json, out/hf/build/ (scripts + recipe, no data).
"""
import glob, json, os, re, shutil

ORG = "Lucasgitguy-co"
NAME = "K2-Horizon-4x0.9B-MoE-Cyber"
BASE = f"{ORG}/K2-Horizon-4x0.9B-MoE-heretic"
REPO = f"{ORG}/{NAME}"
R_MLX8, R_MLX4, R_GGUF = f"{REPO}-MLX-8bit", f"{REPO}-MLX-4bit", f"{REPO}-GGUF"
SPACE = f"{ORG}/K2-Horizon-Cyber-Chat"
HF = "https://huggingface.co"

rep = json.load(open("out/report.json"))
size = json.load(open("work/size.json"))
acfg = json.load(open("work/adapters/adapter_config.json"))
prog = json.load(open("work/adapters/progress.json"))
stats = json.load(open("data/sft/stats.json"))
par32 = json.load(open("work/logs/parity_fused_fp32_l6.json"))
par16 = json.load(open("work/logs/parity_fused_bf16.json"))
metrics = [json.loads(l) for l in open("work/logs/metrics.jsonl")]
vals = [m for m in metrics if "val_loss" in m]
trains = [m for m in metrics if "train_loss" in m]
assert prog["micro_batches_done"] >= prog["of"], "training not finished"
for k in ("base", "tuned"):
    assert k in rep, f"out/report.json has no '{k}' entry: run ./run.sh eval"

f3 = lambda x: f"{x:.3f}"
def acc(name, task):
    r = rep.get(name, {}).get(task)
    return f3(r["acc"]) if r else "–"
def loss(name):
    r = rep.get(name, {}).get("valloss")
    return f"{r['loss']:.3f}" if r else "–"

hours = sum(10 / m["iterations_per_second"] for m in trains if m.get("iterations_per_second")) / 3600
rows = size["rows"]
# exact answer tokens trained (1 epoch over the first `rows` rows, whole batches only)
_ans = [len(r["tokens"]) - r["offset"] for r in map(json.loads, open("data/sft/train.jsonl").readlines()[:rows])]
tokens = sum(_ans)
modal = None
if os.path.exists("work/logs/modal.log"):
    m_ = re.findall(r"MODAL_STOP at (\d+)/(\d+) micro-batches after ([\d.]+) min", open("work/logs/modal.log").read())
    if m_:
        modal = {"done": int(m_[-1][0]), "of": int(m_[-1][1]), "minutes": float(m_[-1][2])}
if modal:
    WHERE = (f"Modal L40S GPU for the first {modal['done']:,} of {modal['of']:,} micro-batches "
             f"({modal['minutes']:.0f} min, PyTorch with an exact copy of the MLX LoRA/optimizer), then a MacBook Air M4 (16 GB, MLX) "
             f"for the rest (about {hours:.1f} h of training steps)")
else:
    WHERE = f"MacBook Air M4, 16 GB, MLX (mlx-lm 0.32.2), about {hours:.1f} h of training"

first = stats["first_10k_by_cat"]
mix_pct = {c: 100 * n / sum(first.values()) for c, n in first.items()}

RESULTS = f"""| Model | CyberMetric-500 | ARC-Easy (500) | Held-out answer loss |
|---|---|---|---|
| [K2-Horizon-4x0.9B-MoE-heretic]({HF}/{BASE}) (base) | {acc('base', 'cybermetric')} | {acc('base', 'arc')} | {loss('base')} |
| **This model** (bf16) | **{acc('tuned', 'cybermetric')}** | **{acc('tuned', 'arc')}** | **{loss('tuned')}** |
| MLX 8-bit | {acc('mlx-8bit', 'cybermetric')} | – | {loss('mlx-8bit')} |
| MLX 4-bit | {acc('mlx-4bit', 'cybermetric')} | – | {loss('mlx-4bit')} |

Multiple choice is scored by the log-probability of each option letter right after `Answer:` in the
assistant turn, in no-think mode, with the same prompt for every model. CyberMetric-500 is
[tihanyin/CyberMetric]({HF}/datasets/tihanyin/CyberMetric) (Apache-2.0); ARC-Easy is the first 500
questions of the `allenai/ai2_arc` test split. The held-out loss is the mean answer-token loss on the
200 validation rows that were never trained on. Rows whose question matched a CyberMetric or ARC
question were removed from the training data. 500 questions give roughly ±0.02 (one standard error).

**Reading the numbers.** The held-out loss drop is large: the model learned the style and content of the
training answers. The multiple-choice changes are small and within about one standard error, so they show
that general ability (ARC-Easy) held up, not that cybersecurity knowledge clearly improved. The MLX 4-bit
version loses noticeably; prefer 8-bit (MLX) or Q5_K_M and above (GGUF)."""

DATA = f"""| Category | Share of training rows | Source |
|---|---|---|
| Defense instructions | {mix_pct.get('defense', 0):.0f}% | defense-oriented Q&A written for a "cyber-defense assistant" system prompt (both datasets) |
| Causal security analysis | {mix_pct.get('causal', 0):.0f}% | "Security Causal Analysis" answers (attack chain, evidence, detection, recommendations) |
| Vulnerability analysis | {mix_pct.get('vulners', 0):.0f}% | "Analyse this security vulnerability" rows: the advisory details are in the question |
| MITRE ATT&CK | {mix_pct.get('mitre', 0):.0f}% | technique, sub-technique and software explanations |
| CISA KEV | {mix_pct.get('kev', 0):.0f}% | Known Exploited Vulnerabilities questions and advisories |
| Advisory cards (CVE / OSV / GHSA) | {mix_pct.get('cve', 0) + mix_pct.get('osv', 0) + mix_pct.get('ghsa', 0):.0f}% | ID-only lookups, kept small on purpose |
| Kali tool commands | {mix_pct.get('kali', 0):.0f}% | tool flags and example commands |

- **Used:** {rows:,} rows ({tokens / 1e6:.1f}M answer tokens), 1 epoch. Taken from a deduplicated pool of {stats['train_rows']:,}; the run used the first {rows:,} rows, which keep the shares above.
- **Left out on purpose:**
  - Security StackExchange posts (CC BY-SA 4.0, share-alike) and ExploitDB entries (raw exploit code), about {stats['counts']['void_skipped']:,} rows. Rows were kept only when their format was positively recognised, because the dataset's `source` labels are unreliable (StackExchange posts appear under other labels).
  - System prompts. Every row is trained as a plain user → assistant turn.
  - Most templated CVE cards. The base has about 1B active parameters and can't memorise 1.6M CVE records; training on many of them mostly teaches it to invent CVE details.
- **Cleaning:**
  - turned literal `\\n` escape sequences into real newlines;
  - removed duplicates across both datasets: {stats['counts']['dup_vyber']:,} Vyber07 rows were already in Voidreaper;
  - dropped rows over 2,048 tokens and answers under 20 tokens.
- The training row IDs (`dataset:line`) are in [`build/train_ids.txt`]({HF}/{REPO}/blob/main/build/train_ids.txt). The data itself is not re-uploaded."""

DUP_PCT = 100 * stats["counts"]["dup_vyber"] / stats["counts"]["vyber_rows"]
LICENSE_NOTE = f"""**Vyber07/cyber-security licence note.** The dataset card says Apache-2.0, but the dataset's own `LICENSE` file says:
> This dataset contains extracted content from publicly available PDF documents hosted on the official website. It is shared strictly for **educational and research purposes** under the principles of **fair use**. **Commercial use is strictly prohibited.** All original content and copyrights belong to owner of the repo.

Only its two instruction JSONL files were read, and about {DUP_PCT:.0f}% of their rows turned out to be duplicates of Voidreaper rows. If you plan commercial use, review those terms first."""

TRAINING = f"""| | |
|---|---|
| Method | LoRA, rank {acfg['lora_parameters']['rank']}, scale {acfg['lora_parameters']['scale']}, dropout {acfg['lora_parameters']['dropout']}, on attention q/k/v/o and every expert's gate/up/down (per-expert LoRA), merged into the bf16 weights |
| Router | frozen: with top-1 routing the chosen expert's weight is always exactly 1, so the router gets no gradient |
| Format | no-think: an empty `<ifm|think></ifm|think>` block, then the answer (the datasets have no reasoning traces) |
| Schedule | {acfg['micro_batches']:,} micro-batches of {acfg['batch']} = {acfg['optimizer_steps']:,} optimizer steps (grad accumulation {acfg['accum']}), AdamW, LR {acfg['lr']} cosine to {acfg['lr_end']}, 5% warmup, max length {acfg['max_seq']} |
| Held-out answer loss | {loss('base')} (base) → {loss('tuned')} (fine-tuned) |
| Hardware | {WHERE} |
| Port check | MLX port vs the model's own transformers code: top-1 agreement {par32['top1_agree']:.3f} in fp32 (max logit diff {par32['max_abs_logit_diff']:.1e}); {par16['top1_agree']:.3f} on the whole model in bf16 |"""

COMMON_LIMITS = """- **Small model.** About 1B active parameters per token. Expect mistakes, especially exact CVE numbers, dates, versions and tool flags. Verify before you act on an answer.
- **Confident errors seen in testing.** In a spot check of 10 answers, the fine-tuned model described Kerberoasting's mechanism wrongly (it is an offline crack of a service ticket, not an HTTP request) and misread a CVSS vector. Answers sound fluent even when they are wrong.
- **No-think by default.** The default `reasoning_effort` is `none` (answers directly). `high`, `medium` and `low` still exist from the base, but the fine-tune didn't train them.
- **Near-identical experts.** As in the base, the 4 experts started as near-copies. The per-expert LoRA lets them drift apart, but routing was not retrained.
- **Uncensored base.** The base had refusals removed with Heretic, and the fine-tune didn't add them back. Use it for learning, defense and testing you are authorized to do. You are responsible for how you use it.
- English only (the training data is English)."""

CREDITS = f"""- [IFM](https://huggingface.co/IFM) for K2-Horizon-0.9B (Apache-2.0), and [{BASE}]({HF}/{BASE}) for the MoE + Heretic base.
- [Voidreaper2026/cybersec-master-dataset]({HF}/datasets/Voidreaper2026/cybersec-master-dataset) (Apache-2.0; its sources keep their own licences: NVD and CISA KEV public domain, GitHub Advisory Database CC BY 4.0, MITRE ATT&CK, OSV, Vulners).
- [Vyber07/cyber-security]({HF}/datasets/Vyber07/cyber-security) (see the licence note above).
- [tihanyin/CyberMetric]({HF}/datasets/tihanyin/CyberMetric) and [allenai/ai2_arc]({HF}/datasets/allenai/ai2_arc) for evaluation only.
- [MLX / mlx-lm](https://github.com/ml-explore/mlx-lm), [llama.cpp](https://github.com/ggml-org/llama.cpp), [wllama](https://github.com/ngxson/wllama)."""

VERSIONS = f"""| Version | Repo | Runs with |
|---|---|---|
| bf16 (this card's model) | [{NAME}]({HF}/{REPO}) | transformers (`trust_remote_code`) |
| MLX 8-bit | [{NAME}-MLX-8bit]({HF}/{R_MLX8}) | mlx-lm (`--trust-remote-code`) |
| MLX 4-bit | [{NAME}-MLX-4bit]({HF}/{R_MLX4}) | mlx-lm (`--trust-remote-code`) |
| GGUF BF16 / Q8_0 / Q6_K / Q5_K_M / Q4_K_M | [{NAME}-GGUF]({HF}/{R_GGUF}) | llama.cpp, LM Studio, Ollama (llama.cpp build 12110+) |
| Browser | [K2-Horizon Cyber Chat]({HF}/spaces/{SPACE}) | any recent desktop browser, runs locally |"""

TAGS = """- k2-horizon
- moe
- mixture-of-experts
- cybersecurity
- security
- lora
- heretic
- uncensored"""
DS = """datasets:
- Voidreaper2026/cybersec-master-dataset
- Vyber07/cyber-security"""


def header(title, tagline, links):
    return f"""<div align="center">

# {title}

{tagline}

{' · '.join(f'[{t}](#{a})' for t, a in links)}

</div>
"""


# ---------------- normal (transformers) ----------------
hf_card = f"""---
license: apache-2.0
base_model:
- {BASE}
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
- en
{DS}
tags:
{TAGS}
---

{header(NAME, "K2-Horizon-4x0.9B-MoE-heretic fine-tuned for cybersecurity questions: defense, detection, vulnerability analysis, MITRE ATT&CK.",
        [("Usage", "usage"), ("Results", "results"), ("Training data", "training-data"), ("Training", "training"), ("Limits", "limits"), ("Credits", "credits")])}

| | |
|---|---|
| Base | [{BASE}]({HF}/{BASE}) (Apache-2.0) |
| Architecture | `k2_horizon` MoE: 4 experts per layer, top-1 routing, 3.06B total / 1.08B active parameters |
| Fine-tune | LoRA on {rows:,} cybersecurity instruction rows, merged into the weights |
| Context | 128K (YaRN, as the base); trained on sequences up to 2,048 tokens |
| Precision | bf16, 6.1 GB |
| Try it | [in your browser]({HF}/spaces/{SPACE}) (runs locally with wllama) |

{VERSIONS}

## Usage

Needs `transformers` 5.x and `trust_remote_code=True` (the architecture code ships with the repo).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{REPO}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="bfloat16", trust_remote_code=True, device_map="auto")

msgs = [{{"role": "user", "content": "How can a SOC detect Kerberoasting?"}}]
text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)  # reasoning_effort="none" is the default
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=1024, do_sample=True, temperature=0.3, top_p=0.95)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Results

{RESULTS}

## Training data

{DATA}

{LICENSE_NOTE}

## Training

{TRAINING}

<details>
<summary>Reproduce (commands)</summary>

The scripts are in [`build/`]({HF}/{REPO}/tree/main/build).

```bash
./run.sh setup        # venv (mlx-lm 0.32.2, transformers 5.22.2) + llama.cpp b12359 converter
./run.sh download     # pinned base + datasets (+ sha256 check against the Hub)
./run.sh data         # build the SFT set (allow-list, dedupe, no-think rendering)
./run.sh mlx-base     # HF -> MLX layout via the custom k2_horizon_mlx.py
./run.sh check        # round trip, fp32 parity, dry run, fuse/export test (no training)
./run.sh speedtest    # local speed -> rows for one night on the Mac
python -m modal run scripts/modal_train.py --budget-usd 2.75 --local-rows N   # GPU part, budget-capped
./run.sh train        # continues the Modal checkpoint in MLX to the end (resumable)
./run.sh build        # fuse, export, parity, MLX 8/4-bit, GGUF + checks
./run.sh eval         # CyberMetric-500, ARC-Easy, held-out loss
```
</details>

## Limits

{COMMON_LIMITS}

## Credits

{CREDITS}
"""

# ---------------- MLX ----------------
def mlx_card(bits, repo):
    return f"""---
license: apache-2.0
base_model:
- {REPO}
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
language:
- en
{DS}
tags:
{TAGS}
- mlx
---

{header(f"{NAME}-MLX-{bits}bit", f"{bits}-bit MLX version of [{NAME}]({HF}/{REPO}) for Apple silicon.",
        [("Usage", "usage"), ("Results", "results"), ("Limits", "limits")])}

| | |
|---|---|
| Source | [{REPO}]({HF}/{REPO}) (bf16) |
| Quantization | mlx-lm affine, {bits}-bit, group size 64; the 4-way router stays in bf16 |
| Runtime | mlx-lm 0.32.2+ with `--trust-remote-code` |

mlx-lm has no built-in `k2_horizon` MoE, so the architecture ships in this repo as `k2_horizon_mlx.py`, referenced by `"model_file"` in `config.json`. mlx-lm only loads it with `trust_remote_code`. Apps that don't pass that option (LM Studio's MLX engine, for example) won't load this repo; use the [GGUF version]({HF}/{R_GGUF}) there. The port was checked against the model's own transformers code: top-1 agreement {par32['top1_agree']:.3f} in fp32.

{VERSIONS}

## Usage

```bash
pip install "mlx-lm>=0.32.2"
mlx_lm.generate --model {repo} --trust-remote-code --max-tokens 1024 \\
  --prompt "Explain how pass-the-hash works and how to detect it."
mlx_lm.chat --model {repo} --trust-remote-code
```

```python
from mlx_lm import load, generate
model, tok = load("{repo}", trust_remote_code=True)
prompt = tok.apply_chat_template([{{"role": "user", "content": "What does CVSS AV:N/AC:L mean?"}}],
                                 add_generation_prompt=True, tokenize=False)
print(generate(model, tok, prompt, max_tokens=1024))
```

## Results

{RESULTS}

## Limits

{COMMON_LIMITS}
- {bits}-bit quantization changes the model slightly; see the held-out loss above.

Training data, licence notes and credits: see the [main model card]({HF}/{REPO}).
"""

# ---------------- GGUF ----------------
def kld(q):
    p = f"work/logs/kld-{q}.log"
    if not os.path.exists(p):
        return None
    t = open(p).read()
    k = re.search(r"Mean\s+KLD:\s+([\d.]+)", t)
    s = re.search(r"Same top p:\s+([\d.]+)", t)
    ppl = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)", t)
    return (float(k.group(1)) if k else None, float(s.group(1)) if s else None, float(ppl.group(1)) if ppl else None)


gguf_rows = []
for q, note in [("BF16", "reference, lossless"), ("Q8_0", "near-lossless"), ("Q6_K", "very close"),
                ("Q5_K_M", "**recommended**"), ("Q4_K_M", "smaller, some loss")]:
    f = f"out/gguf/{NAME}-{q}.gguf"
    if not os.path.exists(f):
        continue
    k = (0.0, 100.0, None) if q == "BF16" else kld(q)
    gguf_rows.append(f"| [`{NAME}-{q}.gguf`]({NAME}-{q}.gguf) | {os.path.getsize(f) / 1e9:.2f} GB | "
                     f"{'–' if not k or k[0] is None else f'{k[0]:.4f}'} | {'–' if not k or k[1] is None else f'{k[1]:.1f}%'} | {note} |")
shards = sorted(os.path.basename(p) for p in glob.glob("out/gguf/browser/*.gguf"))

gguf_card = f"""---
license: apache-2.0
base_model:
- {REPO}
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
- en
{DS}
tags:
{TAGS}
- gguf
- llama.cpp
---

{header(f"{NAME}-GGUF", f"GGUF files of [{NAME}]({HF}/{REPO}) for llama.cpp, LM Studio and Ollama.",
        [("Files", "files"), ("Usage", "usage"), ("Results", "results"), ("Limits", "limits")])}

| | |
|---|---|
| Source | [{REPO}]({HF}/{REPO}) (bf16) |
| Architecture | `k2-horizon` in llama.cpp, 4 experts, top-1 |
| Runtime | llama.cpp build 12110 or newer; chat template embedded (use `--jinja`) |
| Made with | llama.cpp b12359 `convert_hf_to_gguf.py`; K-quants use an importance matrix from held-out cybersecurity text |

## Files

| File | Size | KLD vs BF16 | Same top token | Notes |
|---|---|---|---|---|
{chr(10).join(gguf_rows)}

KLD was measured with `llama-perplexity --kl-divergence` on 40 × 512 tokens of held-out cybersecurity text that was never trained on. With about 1B active parameters per token this model is sensitive to quantization, so Q5_K_M is the smallest file that stays close to BF16.

`browser/` holds Q5_K_M and Q4_K_M split into 512 MB parts for [the in-browser chat]({HF}/spaces/{SPACE}) (wllama loads the first part and fetches the rest). For llama.cpp, use the single files.

{VERSIONS}

## Usage

```bash
llama-cli -hf {R_GGUF}:Q5_K_M --jinja
llama-server -hf {R_GGUF}:Q5_K_M --jinja -c 8192
```

The embedded template answers directly (no thinking) by default. With llama-server, pass
`"chat_template_kwargs": {{"reasoning_effort": "high"}}` to turn on the base model's thinking mode.

## Results

{RESULTS}

## Limits

{COMMON_LIMITS}

Training data, licence notes and credits: see the [main model card]({HF}/{REPO}).
"""

# ---------------- Space ----------------
space_readme = f"""---
title: K2-Horizon Cyber Chat
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Cybersecurity chat model that runs in your browser
models:
- {R_GGUF}
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# K2-Horizon Cyber Chat

Chat with [{NAME}]({HF}/{REPO}) in your browser. The GGUF model runs on your own device with
[wllama](https://github.com/ngxson/wllama) 3.13.0 (llama.cpp compiled to WebAssembly, vendored in `vendor/wllama`, MIT).
Nothing you type is sent anywhere. The first load downloads about 2 GB, which the browser keeps for next time.
"""

models_json = {"repo_url": f"{HF}/{REPO}", "default": "Q5_K_M", "files": []}
for q, label in [("Q5_K_M", "Q5_K_M · better"), ("Q4_K_M", "Q4_K_M · smaller, faster")]:
    parts = [s for s in shards if f"-{q}-" in s]
    assert parts, f"no browser shards for {q}"
    models_json["files"].append({
        "id": q, "label": label,
        "url": f"{HF}/{R_GGUF}/resolve/main/browser/{parts[0]}",
        "bytes": sum(os.path.getsize(f"out/gguf/browser/{p}") for p in parts)})

# ---------------- write ----------------
open("out/hf/README.md", "w").write(hf_card)
open("out/mlx-8bit/README.md", "w").write(mlx_card(8, R_MLX8))
open("out/mlx-4bit/README.md", "w").write(mlx_card(4, R_MLX4))
open("out/gguf/README.md", "w").write(gguf_card)
open("web/README.md", "w").write(space_readme)
json.dump(models_json, open("web/models.json", "w"), indent=2)

b = "out/hf/build"
os.makedirs(b, exist_ok=True)
for f in glob.glob("scripts/*.py") + glob.glob("scripts/*.sh") + ["scripts/requirements.txt", "run.sh",
          "data/sft/train_ids.txt", "data/sft/stats.json", "data/manifest.json", "work/size.json",
          "work/adapters/adapter_config.json", "work/logs/metrics.jsonl", "out/report.json", "chat_template.jinja"]:
    if os.path.exists(f) and not os.path.basename(f).startswith("._"):
        shutil.copy(f, b)
print("cards written; web/models.json:", json.dumps(models_json, indent=1))
