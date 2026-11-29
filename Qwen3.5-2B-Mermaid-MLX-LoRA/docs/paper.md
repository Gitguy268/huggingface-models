# Qwen3.5 2B Mermaid: MLX vision-stage LoRA

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA)

Reviewed revision: 0b0b4c16c0c1dacffdc38814bddf516a92b0577e

## Abstract

This report documents a recorded MLX vision-stage adaptation for Mermaid generation. Validation token loss decreased and token accuracy increased within the recorded stage; these measurements do not establish improved rendered diagrams or performance against an untouched base model.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3, 4]

The earlier portfolio report provides the organizing distinction between training, model modification, conversion and packaging. This report applies that distinction to one release and uses current records where later experiments supersede the historical overview.

## 2. Model and method

The run uses mlx-community/Qwen3.5-2B-4bit at revision 674aaa7240b91e8012fcad5d791b7dfe5ba90207. Provenance records rank-8 LoRA, alpha 16, assistant-completion-only supervised loss, a frozen vision tower and seed 42. It pins MLX-VLM commit 4693cd0eaf022ae7ef61c6fdb55e17e6399879a7 and the Mermaid dataset revision 21bd67796259d0f5c8bf67d00f45f3d59ba8f73a. The evaluation records 900 training examples, 119 validation examples, 450 iterations, batch size 1, gradient accumulation 4, learning rate 0.00002 and maximum sequence length 2,048. [1, 2, 3, 4]

## 3. Evidence and results

The table transcribes evaluation.json. The earlier portfolio report identifies the stage baseline as an existing text adapter, not the untouched base. The recorded 450 iterations correspond to 113 optimizer steps. Results describe validation token prediction, not a held-out final task benchmark. [1, 2, 3, 4]

| Validation metric | Stage baseline | Final |
| --- | --- | --- |
| val_loss | 0.530451 | 0.486449 |
| val_token_accuracy | 0.861630 | 0.872577 |
| val_perplexity | 1.699698 | 1.626531 |

## 4. Limitations and intended use

The earlier report flags a discrepancy between run example counts and the image-only dataset configuration; exact loader assembly remains necessary to reconcile them. Synthetic rendered diagrams do not establish human-sketch robustness. A lower token loss cannot establish valid Mermaid or faithful graph structure. This MLX adapter requires its recorded 4-bit base and loader and is not a PEFT-format standalone checkpoint. Apache-2.0 attribution is retained.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded validation evaluation.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA/blob/0b0b4c16c0c1dacffdc38814bddf516a92b0577e/README.md).

[2] Lucasgitguy-co. [evaluation.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA/blob/0b0b4c16c0c1dacffdc38814bddf516a92b0577e/evaluation.json).

[3] Lucasgitguy-co. [provenance.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA/blob/0b0b4c16c0c1dacffdc38814bddf516a92b0577e/provenance.json).

[4] Lucasgitguy-co. [environment.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA/blob/0b0b4c16c0c1dacffdc38814bddf516a92b0577e/environment.json).

[5] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
