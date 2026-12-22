---
license: apache-2.0
base_model: xiaomi-research/Xiaomi-OCR-0
library_name: mlx-vlm
datasets:
- naver-clova-ix/cord-v2
tags:
- mlx
- lora
- receipt-extraction
pipeline_tag: image-text-to-text
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [OCR and document extraction](https://huggingface.co/collections/Lucasgitguy-co/ocr-and-document-extraction-6aef2dccec54b8ce4d273468)
<!-- /model-research-publication -->

# Xiaomi OCR receipt extraction adapter

**Under 1 GB with text boxes:** [Xiaomi-OCR-0-Mirage-MLX](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-Mirage-MLX) · [Xiaomi-OCR-0-Mirage-GGUF](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-Mirage-GGUF) (plain Xiaomi-OCR-0 quants + Mirage, no LoRA).

**GGUF:** [Lucasgitguy-co/Xiaomi-OCR-0-CORD-LoRA-GGUF](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-LoRA-GGUF) (LoRA for llama.cpp).

Experimental MLX 4-bit LoRA adapter for mapping receipt images to CORD JSON.
Requires the original Xiaomi-OCR-0 base and MLX-VLM; this is not a standalone
Transformers checkpoint or a Hugging Face PEFT-format adapter.

Training recipe: supervised assistant-only loss, frozen base/vision weights,
rank 8, alpha 16, learning rate 5e-5, batch size 1, gradient accumulation 8,
up to two passes over the prepared training split. See selected_checkpoint.txt
for the checkpoint selected for publication. Images have a maximum side of
640 pixels. Examples exceeding 1,536 processed tokens are excluded entirely.
See preparation.json for retained split sizes, train.json for configuration,
and requirements-lock.txt for the installed environment.

## Data and attribution

Uses NAVER CLOVA's [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2),
distributed under CC BY 4.0. Images are resized and gt_parse annotations are
converted to assistant JSON targets. Official train/validation/test splits
remain separate. Base model: [Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0),
published under Apache 2.0. Training data are not included in this adapter repo.

## Evaluation and limitations

See baseline.json, quantized-baseline.json, and finetuned.json for measured
results after running evaluation. No improvement is claimed in advance.
Metrics cover the resized, length-filtered test subset, not the full official
CORD benchmark. The base model's pretraining overlap with CORD is unknown.
Results do not establish improved general OCR. Small print can become unreadable
at this image resolution; JSON fields can be missing or hallucinated.

## Load with MLX-VLM

Install the environment described in RUN.md, download this adapter repository,
and use:

```python
from mlx_vlm import load
from mlx_vlm.trainer import prepare_model_for_training

model, processor = load("xiaomi-research/Xiaomi-OCR-0")
model = prepare_model_for_training(model, checkpoint_path="/path/to/adapter/weights.safetensors")
model.eval()
```

Keep adapter_config.json beside weights.safetensors; its metadata restores
the quantized base representation. See evaluate.py for prompt and image usage.

## Licence

The adapter is Apache-2.0 (see `LICENSE` and `NOTICE`). The base model Xiaomi-OCR-0 is Apache-2.0. The CORD v2 training data is CC BY 4.0, by NAVER CLOVA, and is not included.

## Benchmark

From the evaluation files already in this repo (`baseline.json`, `quantized-baseline.json`, `finetuned.json`), measured when the adapter was trained: 100 examples of the CORD v2 test split, resized and length-filtered, so not the official CORD benchmark. Leaf micro F1 compares every JSON path and value exactly (menu order counts).

| Model | Valid JSON | Exact JSON match | Leaf micro F1 |
|---|---:|---:|---:|
| Xiaomi-OCR-0 | 66% | 0% | 0.040 |
| Xiaomi-OCR-0, quantized | 67% | 0% | 0.002 |
| Xiaomi-OCR-0 + this adapter | 59% | 9% | 0.294 |

The adapter makes far more fields come out right, but slightly fewer answers parse as JSON. Collected into this card on 2026-12-08; nothing was rerun.

## Calibration and training

`calibration/README.md` explains which calibration applies to this repo. `training/` explains how the model was trained and how to fine-tune it. Tooling: [lvw-calibrate](https://github.com/Gitguy268/lvw-calibrate).
