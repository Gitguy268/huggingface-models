---
language: en
library_name: peft
pipeline_tag: image-text-to-text
tags:
- lora
- adapter
model_name: MiniMind-3V MoE - Vision LoRA Adapter
license: apache-2.0
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [MiniMind vision adapters](https://huggingface.co/collections/Lucasgitguy-co/minimind-vision-adapters-6aef2dcb8bf3704267516142)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md), using the publisher-identified MiniMind-V implementation. The exact historical base checkpoint remains unverified.

# MiniMind-3V MoE — Vision LoRA Adapter

LoRA adapter repository for MiniMind vision-language models. This is an adapter, not a standalone set of base-model weights.

| File | Size (decimal GB) |
| --- | ---: |
| `adapter_model.safetensors` | 0.016 |

## Adapter configuration

- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- PEFT version recorded in configuration: 0.21.2
- Base model class: `MiniMindVLM`
- Saved non-LoRA module: `vision_proj`

The configuration does not specify a base checkpoint. Initialize the matching `MiniMindVLM` implementation and original base weights before loading the adapter.

## Download and loading pattern

```bash
pip install -U huggingface_hub
hf download Lucasgitguy-co/minimind-3v-moe-adapter --local-dir ./minimind-3v-moe-adapter
```

After initializing `base_model` with the original compatible model implementation and weights:

```python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,
    "Lucasgitguy-co/minimind-3v-moe-adapter",
)
model.eval()
```

Use the original base model’s image processor and inference interface. The base model must exist before this snippet is run.

## Evaluation and provenance

This card describes the repository files and configuration. Detailed training data, training procedure, and benchmark results are not documented in the inspected artifacts. Loading examples are guidance, not a claim of measured model quality.

## License and attribution

This release is licensed under **Apache 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream attribution and applicable third-party notices must be retained when redistributing.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)
