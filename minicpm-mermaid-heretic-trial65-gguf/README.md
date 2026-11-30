---
language: en
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- vision-language-model
- mermaid
- minicpm-v
- heretic
model_name: MiniCPM-V 4.7 1B Mermaid Heretic - Trial 65 GGUF
license: apache-2.0
base_model: Lucasgitguy-co/minicpm-mermaid-heretic-trial65
base_model_relation: quantized
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [Mermaid models](https://huggingface.co/collections/Lucasgitguy-co/mermaid-models-6aec32e19fcffdc51361686e)
<!-- /model-research-publication -->


**Usage:** [Step-by-step Windows, Linux and macOS instructions](docs/USAGE.md).

# MiniCPM-V 4.7 1B Mermaid Heretic — Trial 65 GGUF

Trial 65 of the Heretic-modified MiniCPM-V 4.7 1B Mermaid GGUF artifacts for local vision-language inference. The repository contains a Q4_K_M language model and an F16 vision projector; load both for image input.

| File | Size (decimal GB) |
| --- | ---: |
| `mmproj-model-f16.gguf` | 1.109 |
| `model-Q4_K_M.gguf` | 0.672 |
| `model-f16.gguf` | 2.024 |

## Download and run

```bash
pip install -U huggingface_hub
hf download Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf --local-dir ./minicpm-mermaid-heretic-trial65-gguf
```

Use a llama.cpp build that supports MiniCPM-V 4.7 and its projector architecture. With the downloaded files:

```bash
llama-mtmd-cli \
  -m ./minicpm-mermaid-heretic-trial65-gguf/model-Q4_K_M.gguf \
  --mmproj ./minicpm-mermaid-heretic-trial65-gguf/mmproj-model-f16.gguf \
  --image diagram.png \
  -p "Convert this diagram into Mermaid code."
```

The command is an example and was not inference-tested as part of this documentation update. Check your runtime’s MiniCPM-V 4.7 support before downloading.

The optional `model-f16.gguf` is a F16 (16-bit floating-point) language-model alternative. The `trial65` name identifies this variant; no comparative quality results are documented here.

## One-file bundle

`minicpm-mermaid-heretic-trial65-bundle.gguf` (1.781 GB) holds `model-Q4_K_M.gguf` and `mmproj-model-f16.gguf` in one file, byte for byte. The name has no quant tag or "mmproj" in it, so llama.cpp `-hf`, Ollama and LM Studio keep picking the separate files. Use it if you'd rather download one file. llama.cpp can't run the bundle directly, because it always needs the model and mmproj as two files. Unpack it with `gguf_bundle.py` (Python 3, no packages needed):

```bash
hf download Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf minicpm-mermaid-heretic-trial65-bundle.gguf gguf_bundle.py --local-dir .
python3 gguf_bundle.py unpack minicpm-mermaid-heretic-trial65-bundle.gguf -o .
```

The script checks each file's sha256 while it unpacks. `python3 gguf_bundle.py list <bundle>` shows what's inside.

Only the Q4_K_M model is bundled. `model-f16.gguf` stays a separate download.

Checked 2026-11-16: the unpacked files have the same sha256 as the separate files in this repo.

## Related checkpoint

[minicpm-mermaid-heretic-trial65](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65)

## Evaluation and provenance

This card describes the repository files and configuration. Detailed training data, training procedure, and benchmark results are not documented in the inspected artifacts. Loading examples are guidance, not a claim of measured model quality.

## License and attribution

This release is licensed under **Apache 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream attribution and applicable third-party notices must be retained when redistributing. The license of the Heretic tool is separate from the license of the model artifacts.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)

Related project data: [text and image collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images) and [original English/Dutch text collection](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl). These links describe related project resources; they do not establish the exact training split of every checkpoint.
