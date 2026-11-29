# LFM3-VL 2B Heretic: GGUF conversion

Lucas van de weerd | Lucasgitguy-co | 7 November 2026 | Version 1.0

Repository: [Lucasgitguy-co/lfm3-vl-2b-heretic-gguf](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic-gguf)

Reviewed revision: 8b19dd4fc3bc8f7df18fb6665426955177340259

## Abstract

This report documents the gguf conversion of LFM3-VL 2B Heretic, its published lineage and deployment contract. It distinguishes format conversion from model training and preserves the limits of the available evaluation evidence.

## 1. Scope and related work

This technical report reconstructs the release from pinned repository artifacts and the publisher's earlier portfolio report. It is an AI-assisted documentation synthesis, not an independent rerun or a peer-reviewed publication. Reported measurements belong to the original release records. [1, 2, 3]

The earlier portfolio report provides the organizing distinction between training, model modification, conversion and packaging. This report applies that distinction to one release and uses current records where later experiments supersede the historical overview.

## 2. Model and method

The release packages a Q4_K_M language-model GGUF with a separately converted F16 vision projector. The card records conversion on 30 October 2026 from revision e81e03b28d228cb8c2676eb339c3404fb73b45b5: convert the language model to F16, quantize it, and convert the projector separately. Tokenizer metadata was adapted for the conversion API without changing its vocabulary. [1, 2, 3]

## 3. Evidence and results

A recorded CPU smoke test used a solid-red image and a color question; the answer identified red. This supports a limited load-and-image-inference check of the two-file pair. GPU operation, broad visual accuracy and BF16-versus-GGUF quality were not measured in that check. [1, 2, 3]



## 4. Limitations and intended use

The historical Heretic modification command, search configuration, data and before/after task measurements remain incomplete. The name does not establish measured refusal changes or a quality ranking. LFM Open License v1.0 terms continue to apply to the weights and derivatives; documentation licensing does not replace them. For image input, use the matching processor/projector and a runtime supporting this architecture.

## 5. Reproducibility and conclusion

The source snapshot above fixes what was reviewed. The linked source files and source-manifest.json record the evidence used, including file hashes. Consult the repository's usage instructions and recorded dependencies for execution. No new model training, inference benchmark, or claimed state-of-the-art result was introduced in preparing this report. Evidence status: recorded smoke test.

## References

[1] Lucasgitguy-co. [README.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic-gguf/blob/8b19dd4fc3bc8f7df18fb6665426955177340259/README.md).

[2] Lucasgitguy-co. [docs/PROVENANCE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic-gguf/blob/8b19dd4fc3bc8f7df18fb6665426955177340259/docs/PROVENANCE.md).

[3] Lucasgitguy-co. [docs/USAGE.md at reviewed revision](https://huggingface.co/Lucasgitguy-co/lfm3-vl-2b-heretic-gguf/blob/8b19dd4fc3bc8f7df18fb6665426955177340259/docs/USAGE.md).

[4] Lucasgitguy-co. [Local Model Adaptation Across Vision Diagrams Geometry and Game Decisions](https://huggingface.co/Lucasgitguy-co/image3d-student/blob/main/docs/references/model-evolution-paper.md). Historical portfolio report, 5 November 2026; its proposed v2 experiment is superseded by later release records.
