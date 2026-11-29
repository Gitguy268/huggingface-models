---
base_model: Qwen/Qwen3.5-2B
library_name: mlx
pipeline_tag: text-generation
tags: [pi, text-generation]
datasets: [NousResearch/arete-data-pairs, harness-hub/termgrade-train-harbor, ai-and/termgrade-environments]
---

# Qwen3.5-2B-Pi-Arete-36124c01-MLX-4bit

Text-only pilot model derived from Qwen/Qwen3.5-2B at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.

> **Release gate: FAILED.** Training did not make this model better at the held-out Pi tasks than the
> model it started from. It is published as-is so the result can be inspected; the base model is the safer choice.
>
> | Rule (set before training) | Start | This release | Result |
> |---|---:|---:|---|
> | More held-out Pi tasks passed than the untrained start | 0/2 | 0/2 | **FAIL** |
> | At least one task solved by editing and then testing |  | 0 | **FAIL** |
> | Civic quiz correct not lower | 14 | 14 | pass |
> | Direct letter answers not lower | 14 | 14 | pass |

It keeps the dense architecture of its parent. Attention LoRA adapters were merged into the weights.

The Pi turns were earned by MiniCPM5: 11 verifier-passing turns from task_00000_3fb526. This model passed none of its own 10 training attempts, so it was trained on those turns, re-rendered in its own chat format.
The attention adapters trained for 64 updates using 8 verified Pi turns and 896 filtered Arete examples.
The checkpoint uses existing teacher responses. Pi rollouts used isolated software tasks and hidden verifiers.

The scores below were measured on the Q4_K_M GGUF build of this checkpoint, served by llama-server. The MLX build itself passed a load and tool-call check on Apple silicon.

| Local pilot measurement | Dense | This release |
|---|---:|---:|
| Pi tasks passed / 2 | 0 | 0 |
| Civic quiz correct / 14 | 14 | 14 |
| Direct letter answers / 14 | 14 | 14 |
| Valid Pi tool calls | 30 | 33 |

Runtime used for the measurement: `version: 1.0.0-dev (build 1, commit ad9d9e8)
built with GNU 14.2.0 for Linux x86_64`. The observed end-to-end throughput on open civic responses was 21.12343693056984 generated tokens per second.

These are small pilot evaluations. Directness measures compliance with a forced-choice answer format.
The suite does not establish broader political neutrality, general coding ability, or blanket refusal behavior.

## Use with Pi

```sh
python -m mlx_lm.server --model Lucasgitguy-co/Qwen3.5-2B-Pi-Arete-36124c01-MLX-4bit --port 8080
```

Merge the provider from `pi-models.json` into your Pi configuration and select `local/Lucasgitguy-co/Qwen3.5-2B-Pi-Arete-36124c01-MLX-4bit`.

Training run `36124c017192e1a7edf0c02474f5629daba0730cfadd79b3ce46431cca41f4c8`. Consult the upstream model and dataset cards for license and provenance.
