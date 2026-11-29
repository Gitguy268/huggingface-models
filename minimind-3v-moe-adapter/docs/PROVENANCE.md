# Provenance and reproducibility

Repository: `Lucasgitguy-co/minimind-3v-moe-adapter`.

Documentation audit: 2026-11-01. Inspected repository revision: `336c4f0b81b4d29fc58cf972317d95013a46151c`.

Upstream model family: [jingyaogong/minimind-3v-moe](https://huggingface.co/jingyaogong/minimind-3v-moe).

The family reference identifies the upstream project. An exact original base revision and complete run manifest have not been established for this artifact. It is not a claim that the current upstream main branch reproduces this release.

## Evaluation status

No new inference run, benchmark, or training was performed in this documentation update. Existing explicitly documented smoke-test results are retained in the README. The labels `Heretic`, `run2`, and `trial65` identify releases; they are not quality rankings.

## Reproduction gaps

A complete reproduction requires the exact source revision, training-data snapshot and split, training/modification command, dependency versions, seeds, and evaluation outputs. Missing evidence is not filled with inferred benchmark scores. The adapter has no resolvable base model in its configuration and depends on `model.model_vlm.MiniMindVLM`; supply the matching implementation and original checkpoint. The saved `vision_proj` module must be restored together with the LoRA tensors. 
