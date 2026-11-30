# MiniCPM Mermaid: Trial 65 Heretic GGUF

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf)

Reviewed revision: c487fa22912797d5cea03767806c2ee94b5c40d1

## Abstract

This artifact report describes the Trial 65 Heretic GGUF release for local diagram-to-Mermaid experiments. The contribution established by the inspected records is an available model artifact and its runtime contract; a measured diagram-quality improvement is not established.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3]

The earlier portfolio report separates adapters, full checkpoints and quantized exports. This report uses that same distinction and does not count deployment formats as independent pretraining experiments.

## 2. Model and method

The release contains model-Q4_K_M.gguf (0.672 GB) and mmproj-model-f16.gguf (1.109 GB), according to the model card. Image inference requires both files and a llama.cpp build supporting MiniCPM-V 4.7. An optional model-f16.gguf (2.024 GB) provides a floating-point language-model alternative. The declared parent is the corresponding publisher BF16 checkpoint. The family reference is openbmb/MiniCPM-V-4.7-1B. Project relationships do not prove an exact adapter-merge or modification history. [1, 2, 3]

## 3. Evidence and results

No held-out Mermaid parsing, graph-structure, rendering-fidelity or refusal evaluation is documented for this release. Download and inference commands in the card are usage examples, not evaluation results. The publisher's related text and image datasets provide project context but do not establish the precise training split of this checkpoint. [1, 2, 3]



## 4. Limitations and intended use

The labels Heretic and trial65 identify artifacts, not ranked results. A reproducible comparison needs the original base revision, modification tool/version, selected trial, data snapshot, prompt set and matched before/after measurements. Validate generated diagram syntax and semantics before relying on outputs. Apache-2.0 and retained upstream notices apply as recorded in the repository.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: artifact documentation.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf/blob/c487fa22912797d5cea03767806c2ee94b5c40d1/README.md).

[2] Lucasgitguy-co. [docs/PROVENANCE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf/blob/c487fa22912797d5cea03767806c2ee94b5c40d1/docs/PROVENANCE.md).

[3] Lucasgitguy-co. [docs/USAGE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf/blob/c487fa22912797d5cea03767806c2ee94b5c40d1/docs/USAGE.md).

[4] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
