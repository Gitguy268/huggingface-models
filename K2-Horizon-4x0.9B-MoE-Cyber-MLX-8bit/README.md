---
license: apache-2.0
base_model:
- Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber
base_model_relation: quantized
library_name: mlx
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
- mlx
---

<div align="center">

# K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit

8-bit MLX version of [K2-Horizon-4x0.9B-MoE-Cyber](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber) for Apple silicon.

[Usage](#usage) · [Results](#results) · [Limits](#limits)

</div>


| | |
|---|---|
| Source | [Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber) (bf16) |
| Quantization | mlx-lm affine, 8-bit, group size 64; the 4-way router stays in bf16 |
| Runtime | mlx-lm 0.32.2+ with `--trust-remote-code` |

mlx-lm has no built-in `k2_horizon` MoE, so the architecture ships in this repo as `k2_horizon_mlx.py`, referenced by `"model_file"` in `config.json`. mlx-lm only loads it with `trust_remote_code`. Apps that don't pass that option (LM Studio's MLX engine, for example) won't load this repo; use the [GGUF version](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-GGUF) there. The port was checked against the model's own transformers code: top-1 agreement 1.000 in fp32.

| Version | Repo | Runs with |
|---|---|---|
| bf16 (this card's model) | [K2-Horizon-4x0.9B-MoE-Cyber](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber) | transformers (`trust_remote_code`) |
| MLX 8-bit | [K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit) | mlx-lm (`--trust-remote-code`) |
| MLX 4-bit | [K2-Horizon-4x0.9B-MoE-Cyber-MLX-4bit](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-4bit) | mlx-lm (`--trust-remote-code`) |
| GGUF BF16 / Q8_0 / Q6_K / Q5_K_M / Q4_K_M | [K2-Horizon-4x0.9B-MoE-Cyber-GGUF](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-GGUF) | llama.cpp, LM Studio, Ollama (llama.cpp build 12110+) |
| Browser | [K2-Horizon Cyber Chat](https://huggingface.co/spaces/Lucasgitguy-co/K2-Horizon-Cyber-Chat) | any recent desktop browser, runs locally |

## Usage

```bash
pip install "mlx-lm>=0.32.2"
mlx_lm.generate --model Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit --trust-remote-code --max-tokens 1024 \
  --prompt "Explain how pass-the-hash works and how to detect it."
mlx_lm.chat --model Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit --trust-remote-code
```

```python
from mlx_lm import load, generate
model, tok = load("Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-MLX-8bit", trust_remote_code=True)
prompt = tok.apply_chat_template([{"role": "user", "content": "What does CVSS AV:N/AC:L mean?"}],
                                 add_generation_prompt=True, tokenize=False)
print(generate(model, tok, prompt, max_tokens=1024))
```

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
- 8-bit quantization changes the model slightly; see the held-out loss above.

Training data, licence notes and credits: see the [main model card](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber).
