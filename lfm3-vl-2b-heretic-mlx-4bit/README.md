---
language: en
library_name: mlx
pipeline_tag: image-text-to-text
tags:
- mlx
- heretic
model_name: LFM3-VL 2B Heretic - MLX 4-bit
license: other
license_name: lfm-open-license-v1.0
license_link: LICENSE
base_model: Lucasgitguy-co/lfm3-vl-2b-heretic
base_model_relation: quantized
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [LFM vision-language](https://huggingface.co/collections/Lucasgitguy-co/lfm-vision-language-6aef2dcb0a92787c93414433)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md).

# LFM3-VL 2B Heretic — MLX 4-bit

4-bit MLX export for Apple Silicon of the LFM3-VL-2B Heretic checkpoint.

| File | Size (decimal GB) |
| --- | ---: |
| `model.safetensors` | 1.352 |

## Format and compatibility

The configuration specifies 4-bit affine quantization with group size 64. Use an MLX-VLM version with LFM3-VL support on Apple Silicon. These quantized weights require an MLX-compatible loader.

## Download

```bash
pip install -U huggingface_hub
hf download Lucasgitguy-co/lfm3-vl-2b-heretic-mlx-4bit --local-dir ./lfm3-vl-2b-heretic-mlx-4bit
```

## Related formats

- [lfm3-vl-2b-heretic](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic)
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
