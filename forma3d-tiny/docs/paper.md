# Forma3D Tiny: continuation on mesh-derived Gaussian proxies

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/forma3d-tiny](https://huggingface.co/Lucasgitguy-co/forma3d-tiny)

Reviewed revision: e80b8d895cc2e405894473abe4ce40b3472eaca7

## Abstract

This report documents Forma3D Tiny, a 306,321-parameter image-to-Gaussian model. Published paired evaluation records show lower proxy reconstruction loss and higher occupancy IoU than its starting checkpoint on the same held-out distribution. The conclusion is limited to the recorded proxy task.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3, 4]

The earlier portfolio report provides the organizing distinction between training, model modification, conversion and packaging. This report applies that distinction to one release and uses current records where later experiments supersede the historical overview.

## 2. Model and method

The model retains width 64 and a 16 cubed grid, with up to 4,096 Gaussian slots. It continues from Image3D Student's synthetic demonstration checkpoint with a fresh optimizer. Mesh surface samples form Gaussian targets; images are orthographic renders of these proxies on black. No pretrained 3D teacher or natural-photo training is established. 96 mesh assets: 64 Scenario assets and 32 CC0 Objaverse assets, as recorded in the earlier portfolio report and attributions. The evaluation has 14 test groups and 60 views. The run completed 5,000 steps and selected step 4,800. Checkpoint selection uses validation, with test excluded. [1, 2, 3, 4]

## 3. Evidence and results

Both columns are measurements from evaluation.json on the same test set for this release. Loss is a composite cached-target regression objective; occupancy IoU is averaged per view at threshold 0.5. Results from different Forma3D releases use different test distributions and should not be ranked as if they were one common benchmark. [1, 2, 3, 4]

| Test metric | Starting checkpoint | Selected checkpoint |
| --- | --- | --- |
| Mean proxy loss | 0.842823 | 0.584055 |
| Mean occupancy IoU | 0.272567 | 0.307005 |

## 4. Limitations and intended use

Near duplicates can survive exact matching and grouping. The measurements do not establish natural-photo reconstruction, novel-view photorealism, texture fidelity or mesh topology. There are no reported confidence intervals or component ablations. Use centered object images on black and retain dataset attributions. Publisher code/weights are offered under Apache-2.0; source assets retain their own terms.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded held-out proxy evaluation.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/forma3d-tiny/blob/e80b8d895cc2e405894473abe4ce40b3472eaca7/README.md).

[2] Lucasgitguy-co. [evaluation.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/forma3d-tiny/blob/e80b8d895cc2e405894473abe4ce40b3472eaca7/evaluation.json).

[3] Lucasgitguy-co. [training.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/forma3d-tiny/blob/e80b8d895cc2e405894473abe4ce40b3472eaca7/training.json).

[4] Lucasgitguy-co. [config.json at reviewed revision](https://huggingface.co/Lucasgitguy-co/forma3d-tiny/blob/e80b8d895cc2e405894473abe4ce40b3472eaca7/config.json).

[5] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
