---
language: en
library_name: transformers
pipeline_tag: text-generation
tags:
- mermaid
- checkpoints
model_name: MiniMind-3 Mermaid - Run 2 Epoch Checkpoints
license: apache-2.0
base_model: jingyaogong/minimind-3
base_model_relation: finetune
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [Mermaid models](https://huggingface.co/collections/Lucasgitguy-co/mermaid-models-6aec32e19fcffdc51361686e)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md).

# MiniMind-3 Mermaid — Run 2 Epoch Checkpoints

**GGUF:** [Lucasgitguy-co/minimind-mermaid-run2-GGUF](https://huggingface.co/Lucasgitguy-co/minimind-mermaid-run2-GGUF) (of ep3 for llama.cpp).

MiniMind Mermaid run 2 checkpoint collection. The repository stores separate `ep1`, `ep2`, and `ep3` folders, each with model weights, configuration, and tokenizer files.

| File | Size (decimal GB) |
| --- | ---: |
| `ep1/model.safetensors` | 0.256 |
| `ep2/model.safetensors` | 0.256 |
| `ep3/model.safetensors` | 0.256 |

## Load a checkpoint

The inspected `ep3/config.json` declares `Qwen3ForCausalLM`, float16 weights, 8 hidden layers, hidden size 768, and vocabulary size 6,400. This export is a text-generation model; no vision projector is included.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

repo = "Lucasgitguy-co/minimind-mermaid-run2"
checkpoint = "ep3"  # Select ep1, ep2, or ep3 explicitly.
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=checkpoint)
model = AutoModelForCausalLM.from_pretrained(
    repo, subfolder=checkpoint, torch_dtype="auto"
)
```

The export records Transformers 4.57.6. `ep3` is an example selection, not a documented best checkpoint.

## Evaluation and provenance

This card describes the repository files and configuration. Detailed training data, training procedure, and benchmark results are not documented in the inspected artifacts. Loading examples are guidance, not a claim of measured model quality.

## License and attribution

This release is licensed under **Apache 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream attribution and applicable third-party notices must be retained when redistributing.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)

Related project data: [text and image collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images) and [original English/Dutch text collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl). These links describe related project resources; they do not establish the exact training split of every checkpoint.
