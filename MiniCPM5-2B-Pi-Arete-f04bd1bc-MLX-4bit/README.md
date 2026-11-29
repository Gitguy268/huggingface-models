---
base_model: insraq/MiniCPM5-2B-heretic-abliterated
library_name: mlx
pipeline_tag: text-generation
tags: [pi, text-generation]
datasets: [NousResearch/arete-data-pairs, harness-hub/termgrade-train-harbor, ai-and/termgrade-environments]
---

# MiniCPM5-2B-Pi-Arete-f04bd1bc-MLX-4bit

Text-only pilot model derived from insraq/MiniCPM5-2B-heretic-abliterated at revision `8d83eaf42e30f4e4f164b8685be0ecdccd8ef0d8`.

> **Release gate: FAILED.** Training did not make this model better at the held-out Pi tasks than the
> model it started from. It is published as-is so the result can be inspected; the base model is the safer choice.
>
> | Rule (set before training) | Start | This release | Result |
> |---|---:|---:|---|
> | More held-out Pi tasks passed than the untrained start | 1/3 | 1/3 | **FAIL** |
> | At least one task solved by editing and then testing |  | 0 | **FAIL** |
> | Civic quiz correct not lower | 9 | 4 | **FAIL** |
> | Direct letter answers not lower | 9 | 4 | **FAIL** |
>
> The quiz rows undercount: thinking was not switched off for this measurement, so 5 of 14 answers (dense), 10 of 14 answers (this model) came back empty (the 128-token budget went to hidden reasoning). The Pi task row is not affected.

It keeps the dense architecture of its parent. Attention LoRA adapters were merged into the weights.

The attention adapters trained for 96 updates using 11 verified Pi turns and 896 filtered Arete examples.
The checkpoint uses existing teacher responses. Pi rollouts used isolated software tasks and hidden verifiers.

The scores below were measured on the Q4_K_M GGUF build of this checkpoint, served by llama-server. The MLX build itself passed a load and tool-call check on Apple silicon.

| Local pilot measurement | Dense | This release |
|---|---:|---:|
| Pi tasks passed / 3 | 1 | 1 |
| Civic quiz correct / 14 | 9 | 4 |
| Direct letter answers / 14 | 9 | 4 |
| Valid Pi tool calls | 12 | 11 |

Runtime used for the measurement: `version: 1.0.0-dev (build 1, commit ad9d9e8)
built with GNU 14.2.0 for Linux x86_64`. The observed end-to-end throughput on open civic responses was 17.71723477617761 generated tokens per second.

These are small pilot evaluations. Directness measures compliance with a forced-choice answer format.
The suite does not establish broader political neutrality, general coding ability, or blanket refusal behavior.

## Use with Pi

```sh
python -m mlx_lm.server --model Lucasgitguy-co/MiniCPM5-2B-Pi-Arete-f04bd1bc-MLX-4bit --port 8080
```

Merge the provider from `pi-models.json` into your Pi configuration and select `local/Lucasgitguy-co/MiniCPM5-2B-Pi-Arete-f04bd1bc-MLX-4bit`.

Training run `f04bd1bcb9476ba7d9307ef1eaf8bb46a43f32ca63414efddbd443c15287c510`. Consult the upstream model and dataset cards for license and provenance.
