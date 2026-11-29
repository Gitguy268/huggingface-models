# MiniCPM-V 4.7 Mermaid LoRA adapter

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter](https://huggingface.co/Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter)

Reviewed revision: a67818cafe37bedccaea505d4ff53947b9e7a8eb

## Abstract

This report documents a parameter-efficient vision-language adapter and the evidence needed to load and interpret it. The inspected release supports configuration-level statements, while its historical training procedure and task quality remain incompletely documented.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3]

Low-rank adaptation is described by Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models, https://arxiv.org/abs/2106.09685. This methodological reference does not supply missing results for this adapter.

## 2. Model and method

The PEFT configuration records rank 8, alpha 16, dropout 0.05 and PEFT version 0.21.2. The declared implementation is MiniCPMV4_7ForConditionalGeneration. The base is openbmb/MiniCPM-V-4.7-1B at revision 286817f1132b998913a129a221c89b4402b4ab80, identified in the adapter configuration and provenance. The base model must be initialized before applying the adapter; these tensors do not form a standalone model. [1, 2, 3]

## 3. Evidence and results

No documented held-out benchmark or complete run manifest accompanies the inspected adapter. The rank and dropout values describe the saved adapter configuration; they do not reconstruct its training data, number of optimizer updates or measured quality. [1, 2, 3]



## 4. Limitations and intended use

Reproduction requires the historical base, compatible processor and implementation, exact dataset split, optimizer settings and validation record. Related Mermaid datasets are not sufficient evidence of the exact training rows. The release retains Apache-2.0 attribution.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: artifact documentation.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter/blob/a67818cafe37bedccaea505d4ff53947b9e7a8eb/README.md).

[2] Lucasgitguy-co. [adapter_config.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter/blob/a67818cafe37bedccaea505d4ff53947b9e7a8eb/adapter_config.json).

[3] Lucasgitguy-co. [docs/PROVENANCE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/minicpm-v-4-7-1b-mermaid-adapter/blob/a67818cafe37bedccaea505d4ff53947b9e7a8eb/docs/PROVENANCE.md).

[4] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
