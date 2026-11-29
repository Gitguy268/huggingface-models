# MiniCPM Mermaid: Trial 65 Heretic BF16

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/minicpm-mermaid-heretic-trial65](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65)

Reviewed revision: 868e2b40df33559194f1e6a09bc2bbbf3a7b988b

## Abstract

This artifact report describes the Trial 65 Heretic BF16 release for local diagram-to-Mermaid experiments. The contribution established by the inspected records is an available model artifact and its runtime contract; a measured diagram-quality improvement is not established.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3, 4]

The earlier portfolio report separates adapters, full checkpoints and quantized exports. This report uses that same distinction and does not count deployment formats as independent pretraining experiments.

## 2. Model and method

The repository distributes a full BF16 checkpoint, tokenizer, processor configuration and chat template. Its configuration declares MiniCPMV4_7ForConditionalGeneration and Transformers 5.18.0. The model card lists a 3.109 GB weight file. This is a full-checkpoint release rather than an adapter-only package. The family reference is openbmb/MiniCPM-V-4.7-1B. Project relationships do not prove an exact adapter-merge or modification history. [1, 2, 3, 4]

## 3. Evidence and results

No held-out Mermaid parsing, graph-structure, rendering-fidelity or refusal evaluation is documented for this release. Download and inference commands in the card are usage examples, not evaluation results. The publisher's related text and image datasets provide project context but do not establish the precise training split of this checkpoint. [1, 2, 3, 4]



## 4. Limitations and intended use

The labels Heretic and trial65 identify artifacts, not ranked results. A reproducible comparison needs the original base revision, modification tool/version, selected trial, data snapshot, prompt set and matched before/after measurements. Validate generated diagram syntax and semantics before relying on outputs. Apache-2.0 and retained upstream notices apply as recorded in the repository.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: artifact documentation.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65/blob/868e2b40df33559194f1e6a09bc2bbbf3a7b988b/README.md).

[2] Lucasgitguy-co. [docs/PROVENANCE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65/blob/868e2b40df33559194f1e6a09bc2bbbf3a7b988b/docs/PROVENANCE.md).

[3] Lucasgitguy-co. [docs/USAGE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65/blob/868e2b40df33559194f1e6a09bc2bbbf3a7b988b/docs/USAGE.md).

[4] Lucasgitguy-co. [config.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65/blob/868e2b40df33559194f1e6a09bc2bbbf3a7b988b/config.json).

[5] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
