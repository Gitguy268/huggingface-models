# Spot Snake d1-2B: heuristic move-ranking adaptation

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/spot-snake-d1-2B-v0.1](https://huggingface.co/Lucasgitguy-co/spot-snake-d1-2B-v0.1)

Reviewed revision: baf2bb6a85d3962af091dbf03a44d4377ff57aaa

## Abstract

This report documents the d1-2B decision-model adaptation for Spot's Biscuit Snake. The measured task is agreement with a room-preserving teacher among game-supplied safe candidates. It is not a measurement of game score, win rate or general planning.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3, 4]

The earlier portfolio report provides the organizing distinction between training, model modification, conversion and packaging. This report applies that distinction to one release and uses current records where later experiments supersede the historical overview.

## 2. Model and method

The v0.1 decision dataset contains 14,110 training, 1,785 validation and 1,708 test rows, with episode-based splits and global exact state/option deduplication as described in the earlier report. The recorded run trains a custom rank-8 adapter for two epochs at learning rate 0.0001 and seed 42 on Metal. The earlier report describes a frozen base, low-rank updates in the final feed-forward block, and a target distribution over acceptable teacher winners. Selected adapters are merged into full weights; the stored adapter format is custom, not PEFT. The best epoch is selected by validation agreement. Starting revision: 10e7671d44e4b37700020b1eed3f594c5f2af0b4. [1, 2, 3, 4]

## 3. Evidence and results

The table reports metrics.json. Validation and test are distinct splits; the base validation result is not a base test result. The model card records 32-row reload and GGUF move-equivalence checks. These are small checks rather than full quantized test evaluations. [1, 2, 3, 4]

| Measurement | Rows | Teacher agreement |
| --- | --- | --- |
| Base validation | 1785 | 25.32% |
| Selected validation | 1785 | 99.10% |
| Selected test | 1708 | 99.41% |

## 4. Limitations and intended use

Teacher labels are heuristic and candidate descriptions expose relevant information. Correlated states may remain; high agreement does not establish longer survival or better scores. Keep game legality checks. Post-training confidence is uncalibrated. The release retains the applicable LFM Open License together with Apache-2.0 terms for new contributions, as documented in LICENSE and NOTICE.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded held-out teacher agreement.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-d1-2B-v0.1/blob/baf2bb6a85d3962af091dbf03a44d4377ff57aaa/README.md).

[2] Lucasgitguy-co. [metrics.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-d1-2B-v0.1/blob/baf2bb6a85d3962af091dbf03a44d4377ff57aaa/metrics.json).

[3] Lucasgitguy-co. [training.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-d1-2B-v0.1/blob/baf2bb6a85d3962af091dbf03a44d4377ff57aaa/training.json).

[4] Lucasgitguy-co. [reload-check.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-d1-2B-v0.1/blob/baf2bb6a85d3962af091dbf03a44d4377ff57aaa/reload-check.json).

[5] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
