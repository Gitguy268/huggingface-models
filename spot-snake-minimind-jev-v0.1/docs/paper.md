# Spot Snake MiniMind-JEV: heuristic move-ranking adaptation

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/spot-snake-minimind-jev-v0.1](https://huggingface.co/Lucasgitguy-co/spot-snake-minimind-jev-v0.1)

Reviewed revision: e3bf59d34b534cec9d373102f4a80c3b3212c58e

## Abstract

This report documents the MiniMind-JEV decision-model adaptation for Spot's Biscuit Snake. The measured task is agreement with a room-preserving teacher among game-supplied safe candidates. It is not a measurement of game score, win rate or general planning.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3, 4]

The frozen encoder relates to C-Pack: Packed Resources For General Chinese Embeddings (Xiao et al.), https://arxiv.org/abs/2309.07597. Its upstream embedding results are not Snake results.

## 2. Model and method

The v0.1 decision dataset contains 14,110 training, 1,785 validation and 1,708 test rows, with episode-based splits and global exact state/option deduplication as described in the earlier report. The model freezes BAAI/bge-small-zh-v1.5 and trains a ranking head for five epochs. The earlier report describes deterministic English-to-Chinese task-input translation, AdamW at 0.001, and binary cross-entropy over encoded state/option pairs. The best epoch is selected by validation agreement. Starting revision: fa26d3e20fb7794da500f0311955606f820b6e90. [1, 2, 3, 4]

## 3. Evidence and results

The table reports metrics.json. Validation and test are distinct splits; the base validation result is not a base test result. The selected test agreement remains modest; the records do not establish a test improvement over the base. [1, 2, 3, 4]

| Measurement | Rows | Teacher agreement |
| --- | --- | --- |
| Base validation | 1785 | 56.30% |
| Selected validation | 1785 | 57.70% |
| Selected test | 1708 | 55.80% |

## 4. Limitations and intended use

Teacher labels are heuristic and candidate descriptions expose relevant information. Correlated states may remain; high agreement does not establish longer survival or better scores. Keep game legality checks. Post-training confidence is uncalibrated. The encoder/head release retains MIT notices and has no supported custom-head GGUF conversion.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded held-out teacher agreement.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-minimind-jev-v0.1/blob/e3bf59d34b534cec9d373102f4a80c3b3212c58e/README.md).

[2] Lucasgitguy-co. [metrics.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-minimind-jev-v0.1/blob/e3bf59d34b534cec9d373102f4a80c3b3212c58e/metrics.json).

[3] Lucasgitguy-co. [training.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-minimind-jev-v0.1/blob/e3bf59d34b534cec9d373102f4a80c3b3212c58e/training.json).

[4] Lucasgitguy-co. [reload-check.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-minimind-jev-v0.1/blob/e3bf59d34b534cec9d373102f4a80c3b3212c58e/reload-check.json).

[5] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
