---
language: en
library_name: transformers
pipeline_tag: image-text-to-text
base_model: LiquidAI/LFM3-VL-2B
tags:
- vision-language-model
- heretic
model_name: LFM3-VL 2B Heretic - BF16
license: other
license_name: lfm-open-license-v1.0
license_link: LICENSE
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [LFM vision-language](https://huggingface.co/collections/Lucasgitguy-co/lfm-vision-language-6aef2dcb0a92787c93414433)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md).

# LFM3-VL 2B Heretic — BF16

LFM3-VL-2B Heretic checkpoint in Hugging Face Safetensors format, with a language model, vision encoder, projector, tokenizer, processor configuration, and custom model code.

| File | Size (decimal GB) |
| --- | ---: |
| `model.safetensors` | 3.836 |

## Format and compatibility

The configuration declares `Lfm3VlForConditionalGeneration`, BF16 weights, and Transformers 5.21.0. Use a compatible Transformers release and the model’s image processor and chat template.

## Load

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

repo = "Lucasgitguy-co/lfm3-vl-2b-heretic"
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    repo, torch_dtype="auto", trust_remote_code=True
)
```

The custom-code loading option executes repository Python code. The example initializes the model; image preprocessing and generation should follow the [upstream LFM3-VL guide](https://huggingface.co/LiquidAI/LFM3-VL-2B).

## Related formats

- [lfm3-vl-2b-heretic-mlx-4bit](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic-mlx-4bit)
- [lfm3-vl-2b-heretic-gguf](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic-gguf)

For upstream model information and license terms, see [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B).

## Evaluation and provenance

This card describes the repository files and configuration. Detailed training data, training procedure, and benchmark results are not documented in the inspected artifacts. Loading examples are guidance, not a claim of measured model quality.

## License and attribution

The model weights, derived quantizations, and upstream model implementation remain subject to the **LFM Open License v1.0** in [LICENSE](LICENSE). Its commercial-use limitation applies to derivatives; this release is not an Apache-2.0 model. The publisher’s original documentation additions are available under [Apache 2.0](LICENSE-APACHE-2.0), without changing the terms of upstream material.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)
