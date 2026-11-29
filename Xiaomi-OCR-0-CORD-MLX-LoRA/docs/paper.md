# Xiaomi OCR on CORD: MLX receipt-extraction LoRA

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA)

Reviewed revision: 90fb53d266b4ac60e00d53c0a7ae901178bcfff3

## Abstract

This report documents an MLX LoRA adapter for receipt-image-to-JSON extraction. On the recorded 100-example CORD test split, field-level F1 and exact JSON match increase, while valid JSON rate decreases. The evidence supports a mixed outcome rather than an unqualified OCR improvement.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3, 4, 5, 6, 7, 8]

The earlier portfolio report provides the organizing distinction between training, model modification, conversion and packaging. This report applies that distinction to one release and uses current records where later experiments supersede the historical overview.

## 2. Model and method

The base is xiaomi-research/Xiaomi-OCR-0. The recipe freezes base/vision weights and uses a 4-bit base representation, rank 8, alpha 16, assistant-only supervised loss, learning rate 0.00005, batch size 1 and gradient accumulation 8. Images have maximum side 640 pixels and the token limit is 1,536. preparation.json records 800 training, 100 validation and 100 test examples retained, with zero exclusions. selected_checkpoint.txt names adapters/0001400_weights.safetensors. [1, 2, 3, 4, 5, 6, 7, 8]

## 3. Evidence and results

The table transcribes the three saved evaluation files. The leaf metric matches exact path/value pairs and is sensitive to menu-array order. All evaluations record 100 test examples. The finetuned record sets baseline_quantized=false; in the evaluator this flag selects only the baseline branch, so it must not be read as proof that the adapter uses an unquantized base. The recipe and adapter metadata describe its base quantization. [1, 2, 3, 4, 5, 6, 7, 8]

| Metric | Base | 4-bit baseline | Adapter |
| --- | --- | --- | --- |
| valid_json_rate | 66.00% | 67.00% | 59.00% |
| exact_json_match | 0.00% | 0.00% | 9.00% |
| leaf_micro_f1 | 3.99% | 0.16% | 29.37% |

## 4. Limitations and intended use

No general OCR, full-resolution or out-of-domain claim follows from this receipt subset. Small print may be lost at the resized resolution; fields can be missing or hallucinated. The base model's pretraining overlap with CORD is unknown. Inspect output JSON before downstream use. The base card identifies Apache-2.0 and CORD is CC BY 4.0; the adapter card does not declare a separate adapter license, so no new license is assigned here.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded held-out receipt evaluation.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/README.md).

[2] Lucasgitguy-co. [train.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/train.json).

[3] Lucasgitguy-co. [preparation.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/preparation.json).

[4] Lucasgitguy-co. [baseline.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/baseline.json).

[5] Lucasgitguy-co. [quantized-baseline.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/quantized-baseline.json).

[6] Lucasgitguy-co. [finetuned.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/finetuned.json).

[7] Lucasgitguy-co. [evaluate.py at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/evaluate.py).

[8] Lucasgitguy-co. [selected_checkpoint.txt at reviewed revision](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-CORD-MLX-LoRA/blob/90fb53d266b4ac60e00d53c0a7ae901178bcfff3/selected_checkpoint.txt).

[9] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
