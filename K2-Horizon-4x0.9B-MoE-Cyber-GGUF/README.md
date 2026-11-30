---
license: apache-2.0
base_model:
- Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
- en
datasets:
- Voidreaper2026/cybersec-master-dataset
- Vyber07/cyber-security
tags:
- k2-horizon
- moe
- mixture-of-experts
- cybersecurity
- security
- lora
- heretic
- uncensored
- gguf
- llama.cpp
---

<div align="center">

# K2-Horizon-4x0.9B-MoE-Cyber-GGUF

GGUF files of [K2-Horizon-4x0.9B-MoE-Cyber](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber) for llama.cpp, LM Studio and Ollama.

[Files](#files) · [Usage](#usage) · [Results](#results) · [Limits](#limits)

</div>


| | |
|---|---|
| Source | [Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber) (bf16) |
| Architecture | `k2-horizon` in llama.cpp, 4 experts, top-1 |
| Runtime | llama.cpp build 12110 or newer; chat template embedded (use `--jinja`) |
| Made with | llama.cpp b12359 `convert_hf_to_gguf.py`; K-quants use an importance matrix from held-out cybersecurity text |

## Files

| File | Size | KLD vs BF16 | Same top token | Notes |
|---|---|---|---|---|
| [`K2-Horizon-4x0.9B-MoE-Cyber-BF16.gguf`](K2-Horizon-4x0.9B-MoE-Cyber-BF16.gguf) | 6.12 GB | 0.0000 | 100.0% | reference, lossless |
| [`K2-Horizon-4x0.9B-MoE-Cyber-Q8_0.gguf`](K2-Horizon-4x0.9B-MoE-Cyber-Q8_0.gguf) | 3.25 GB | 0.0018 | 97.7% | near-lossless |
| [`K2-Horizon-4x0.9B-MoE-Cyber-Q6_K.gguf`](K2-Horizon-4x0.9B-MoE-Cyber-Q6_K.gguf) | 2.51 GB | 0.0099 | 95.1% | very close |
| [`K2-Horizon-4x0.9B-MoE-Cyber-Q5_K_M.gguf`](K2-Horizon-4x0.9B-MoE-Cyber-Q5_K_M.gguf) | 2.18 GB | 0.0189 | 93.3% | **recommended** |
| [`K2-Horizon-4x0.9B-MoE-Cyber-Q4_K_M.gguf`](K2-Horizon-4x0.9B-MoE-Cyber-Q4_K_M.gguf) | 1.87 GB | 0.0530 | 89.3% | smaller, some loss |

KLD was measured with `llama-perplexity --kl-divergence` on 40 × 512 tokens of held-out cybersecurity text that was never trained on. With about 1B active parameters per token this model is sensitive to quantization, so Q5_K_M is the smallest file that stays close to BF16.

`browser/` holds Q5_K_M and Q4_K_M split into 512 MB parts for [the in-browser chat](https://huggingface.co/spaces/Lucasgitguy-co/K2-Horizon-Cyber-Chat) (wllama loads the first part and fetches the rest). For llama.cpp, use the single files.

| Version | Repo | Runs with |
|---|---|---|
| bf16 (this card's model) | [K2-Horizon-4x0.9B-MoE-Cyber](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber) | transformers (`trust_remote_code`) |
| MLX 8-bit | [K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit) | mlx-lm (`--trust-remote-code`) |
| MLX 4-bit | [K2-Horizon-4x0.9B-MoE-Cyber-MLX-4bit](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-4bit) | mlx-lm (`--trust-remote-code`) |
| GGUF BF16 / Q8_0 / Q6_K / Q5_K_M / Q4_K_M | [K2-Horizon-4x0.9B-MoE-Cyber-GGUF](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-GGUF) | llama.cpp, LM Studio, Ollama (llama.cpp build 12110+) |
| Browser | [K2-Horizon Cyber Chat](https://huggingface.co/spaces/Lucasgitguy-co/K2-Horizon-Cyber-Chat) | any recent desktop browser, runs locally |

## Usage

```bash
llama-cli -hf Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-GGUF:Q5_K_M --jinja
llama-server -hf Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-GGUF:Q5_K_M --jinja -c 8192
```

The embedded template answers directly (no thinking) by default. With llama-server, pass
`"chat_template_kwargs": {"reasoning_effort": "high"}` to turn on the base model's thinking mode.

## Results

| Model | CyberMetric-500 | ARC-Easy (500) | Held-out answer loss |
|---|---|---|---|
| [K2-Horizon-4x0.9B-MoE-heretic](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic) (base) | 0.714 | 0.782 | 1.686 |
| **This model** (bf16) | **0.732** | **0.770** | **1.020** |
| MLX 8-bit | 0.732 | – | 1.021 |
| MLX 4-bit | 0.684 | – | 1.162 |

Multiple choice is scored by the log-probability of each option letter right after `Answer:` in the
assistant turn, in no-think mode, with the same prompt for every model. CyberMetric-500 is
[tihanyin/CyberMetric](https://huggingface.co/datasets/tihanyin/CyberMetric) (Apache-2.0); ARC-Easy is the first 500
questions of the `allenai/ai2_arc` test split. The held-out loss is the mean answer-token loss on the
200 validation rows that were never trained on. Rows whose question matched a CyberMetric or ARC
question were removed from the training data. 500 questions give roughly ±0.02 (one standard error).

**Reading the numbers.** The held-out loss drop is large: the model learned the style and content of the
training answers. The multiple-choice changes are small and within about one standard error, so they show
that general ability (ARC-Easy) held up, not that cybersecurity knowledge clearly improved. The MLX 4-bit
version loses noticeably; prefer 8-bit (MLX) or Q5_K_M and above (GGUF).

## Limits

- **Small model.** About 1B active parameters per token. Expect mistakes, especially exact CVE numbers, dates, versions and tool flags. Verify before you act on an answer.
- **Confident errors seen in testing.** In a spot check of 10 answers, the fine-tuned model described Kerberoasting's mechanism wrongly (it is an offline crack of a service ticket, not an HTTP request) and misread a CVSS vector. Answers sound fluent even when they are wrong.
- **No-think by default.** The default `reasoning_effort` is `none` (answers directly). `high`, `medium` and `low` still exist from the base, but the fine-tune didn't train them.
- **Near-identical experts.** As in the base, the 4 experts started as near-copies. The per-expert LoRA lets them drift apart, but routing was not retrained.
- **Uncensored base.** The base had refusals removed with Heretic, and the fine-tune didn't add them back. Use it for learning, defense and testing you are authorized to do. You are responsible for how you use it.
- English only (the training data is English).

Training data, licence notes and credits: see the [main model card](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber).
