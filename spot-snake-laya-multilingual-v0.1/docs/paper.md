# Spot Snake Laya: multilingual typed-decision adaptation

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/spot-snake-laya-multilingual-v0.1](https://huggingface.co/Lucasgitguy-co/spot-snake-laya-multilingual-v0.1)

Reviewed revision: caa63a22430b084d2d02e571b78f6cdbf1a4cf9b

## Abstract

This report documents English/Dutch task adaptation of Laya for room-then-heading move selection. Recorded challenge-slice measurements show high teacher agreement, while the legacy set is nearly solved by a heading baseline. The report separates held-out test measurements from in-sample calibration diagnostics.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3]

The earlier portfolio report provides the organizing distinction between training, model modification, conversion and packaging. This report applies that distinction to one release and uses current records where later experiments supersede the historical overview.

## 2. Model and method

The starting model is convaiinnovations/laya-multilingual at revision 1720e3e3357cfe1e281542e223f8273b0890ca34. The encoder and decision head were trained for three epochs using Laya RLCD on Apple M4. The card records 5,600 training rows and 400 training-split rows reserved for temperature fitting. train_report.json records encoder learning rate 0.000025, head learning rate 0.0001, microbatch 4 and accumulation 8. [1, 2, 3]

## 3. Evidence and results

The table comes from spot-snake-test.json. English and Dutch challenge prompts share boards; 1,600 rows are not 1,600 independent board scenarios. The fitted choice temperature is approximately 1.0, and held-out combined-challenge ten-bin ECE is 0.0483. The calibration report explicitly marks its 400-row evaluation in-sample, so those scores are not substituted for held-out performance. [1, 2, 3]

| Slice | Rows | Base | Tuned | Heading |
| --- | --- | --- | --- | --- |
| Legacy English | 1708 | 53.57% | 100.00% | 99.94% |
| Challenge combined | 1600 | 46.81% | 99.94% | 62.75% |
| Challenge English | 800 | 46.88% | 100.00% | 62.75% |
| Challenge Dutch | 800 | 46.75% | 99.88% | 62.75% |
| Heading-loses slice | 400 | 18.00% | 99.75% | 0.00% |

## 4. Limitations and intended use

The heading baseline is 99.94% on legacy test, which limits the evidential value of that slice alone. The challenge includes cases where heading loses; matching the teacher there still does not establish optimal gameplay. Game score and win rate need rollouts. Retain legality checks. Task data cover English and Dutch, not all languages supported by the upstream model. Apache-2.0 terms are retained.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded held-out teacher agreement.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-laya-multilingual-v0.1/blob/caa63a22430b084d2d02e571b78f6cdbf1a4cf9b/README.md).

[2] Lucasgitguy-co. [spot-snake-test.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-laya-multilingual-v0.1/blob/caa63a22430b084d2d02e571b78f6cdbf1a4cf9b/spot-snake-test.json).

[3] Lucasgitguy-co. [train_report.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/spot-snake-laya-multilingual-v0.1/blob/caa63a22430b084d2d02e571b78f6cdbf1a4cf9b/train_report.json).

[4] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
