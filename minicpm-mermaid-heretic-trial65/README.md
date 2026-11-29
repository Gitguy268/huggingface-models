---
language: en
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- mermaid
- vision-language-model
- minicpm-v
- heretic
model_name: MiniCPM-V 4.7 1B Mermaid Heretic - Trial 65 BF16
license: apache-2.0
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [Mermaid models](https://huggingface.co/collections/Lucasgitguy-co/mermaid-models-6aec32e19fcffdc51361686e)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md).

# MiniCPM-V 4.7 1B Mermaid Heretic — Trial 65 BF16

MiniCPM Mermaid Heretic trial65 variant in Hugging Face Safetensors format. The repository includes weights, tokenizer, chat template, and processor configuration.

| File | Size (decimal GB) |
| --- | ---: |
| `model.safetensors` | 3.109 |

## Compatibility and download

The configuration declares `MiniCPMV4_7ForConditionalGeneration`, BF16 weights, and Transformers 5.18.0. Use a Transformers release that includes this architecture, along with its corresponding processor and chat template.

```bash
pip install -U huggingface_hub
hf download Lucasgitguy-co/minicpm-mermaid-heretic-trial65 --local-dir ./minicpm-mermaid-heretic-trial65
```

For diagram-to-code experiments, an example prompt is: “Convert this diagram into Mermaid code.” Validate generated Mermaid before using it.

## GGUF variant

[minicpm-mermaid-heretic-trial65-gguf](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf)

## Evaluation and provenance

This card describes the repository files and configuration. Detailed training data, training procedure, and benchmark results are not documented in the inspected artifacts. Loading examples are guidance, not a claim of measured model quality.

## License and attribution

This release is licensed under **Apache 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream attribution and applicable third-party notices must be retained when redistributing. The license of the Heretic tool is separate from the license of the model artifacts.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)

Related project data: [text and image collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images) and [original English/Dutch text collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl). These links describe related project resources; they do not establish the exact training split of every checkpoint.
