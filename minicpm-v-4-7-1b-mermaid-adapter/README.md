---
language: en
library_name: peft
pipeline_tag: image-text-to-text
tags:
- lora
- adapter
- mermaid
- minicpm-v
- vision-language-model
model_name: MiniCPM-V 4.7 1B Mermaid - LoRA Adapter
license: apache-2.0
base_model: openbmb/MiniCPM-V-4.7-1B
base_model_relation: adapter
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [Mermaid models](https://huggingface.co/collections/Lucasgitguy-co/mermaid-models-6aec32e19fcffdc51361686e)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md).

# MiniCPM-V 4.7 1B Mermaid — LoRA Adapter

**GGUF:** [Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter-GGUF](https://huggingface.co/Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter-GGUF) (LoRA for llama.cpp).

LoRA adapter repository for the MiniCPM-V 4.7 Mermaid project. This is an adapter, not a standalone set of base-model weights.

| File | Size (decimal GB) |
| --- | ---: |
| `adapter_model.safetensors` | 0.020 |

## Adapter configuration

- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- PEFT version recorded in configuration: 0.21.2
- Base model class: `MiniCPMV4_7ForConditionalGeneration`

The adapter configuration resolves the original base checkpoint as `openbmb/MiniCPM-V-4.7-1B`, pinned to revision `286817f1132b998913a129a221c89b4402b4ab80`. This revision was verified against the local base download metadata and matching configuration. Initialize that base model and its processor before applying this adapter.

## Download and loading pattern

```bash
pip install -U huggingface_hub
hf download Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter --local-dir ./minicpm-v-4-7-1b-mermaid-adapter
```

After initializing `base_model` with the original compatible model implementation and weights:

```python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,
    "Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter",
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

Related project data: [text and image collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images) and [original English/Dutch text collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl). These links describe related project resources; they do not establish the exact training split of every checkpoint.
