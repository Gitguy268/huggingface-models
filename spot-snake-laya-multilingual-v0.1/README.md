---
license: apache-2.0
library_name: laya
base_model: convaiinnovations/laya-multilingual
datasets:
- Lucasgitguy-co/spot-snake-decisions-v0.2
language:
- en
- nl
tags:
- spot-snake
- system-one
- typed-decisions
---

<!-- model-research-publication -->
**Technical report:** [Read paper](docs/paper.md) · [PDF](docs/paper.pdf) · [BibTeX](docs/citation.bib) · [All models](docs/MODEL_INDEX.md)

**Collection:** [Spot Snake models](https://huggingface.co/collections/Lucasgitguy-co/spot-snake-models-6aec255c05f37ecf15f1fe33)
<!-- /model-research-publication -->

# Spot Snake Laya Multilingual

A Laya typed-decision model post-trained on the room-then-heading teacher for Spot's Biscuit Snake.
The starting checkpoint was [convaiinnovations/laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual/tree/1720e3e3357cfe1e281542e223f8273b0890ca34).

| Held-out slice | Rows | Base | Post-trained | Heading baseline |
|---|---:|---:|---:|---:|
| Legacy test (English) | 1,708 | 53.57% | 100.00% | 99.94% |
| Challenge (combined) | 1,600 | 46.81% | 99.94% | 62.75% |
| Challenge (English) | 800 | 46.88% | 100.00% | 62.75% |
| Challenge (Dutch) | 800 | 46.75% | 99.88% | 62.75% |
| Challenge (heading loses, both languages) | 400 | 18.00% | 99.75% | 0.00% |

Results measure teacher agreement. The English and Dutch challenge cases use the same boards.
Choice temperature fitting returned approximately 1.0. The held-out challenge's ten-bin expected calibration error was 0.0483. See `spot-snake-test.json` for the full breakdown.
Game score and win rate require separate rollouts. Keep the game's legality checks in the move selection path.
The task data cover English and Dutch.

Load with `laya.load()` and pass the current state and a `choice` question containing the legal options.
See the [dataset](https://huggingface.co/datasets/Lucasgitguy-co/spot-snake-decisions-v0.2) for example inputs.

## Browser (ONNX)

`onnx/model_fp16.onnx` (+ `model_fp16.onnx.data`, 644 MB) is the whole model as one fp16 graph for
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on WebGPU. It is what
[Spot's Biscuit Snake](https://github.com/Gitguy268/spot-snake) runs for **AI plays**.
`tokenizer.json` and `tokenizer_config.json` sit at the root as well, for the browser.

- Inputs: `input_ids`, `attention_mask` `[1, s]` int64, `marker_pos` `[1, k]` int64 (the `<mask>` before each option),
  `marker_mask` `[1, k]` bool, `qtype` `[1]` int64 (0 = choice). Output: `logits` `[1, k]`, one per option.
- Build the sequence as `laya.common.build_sequence` does, with `max_len` 1024 and `head_max_len` 256.
- Checked with ONNX Runtime (CPU): the fp32 graph is within 7e-5 of PyTorch, and fp16 picks the same option
  on every checked row. Teacher agreement of the fp16 graph: legacy test 100.00% (1,708), challenge English
  100.00% (800), challenge Dutch 99.88% (800). See `onnx-check.json`.
- Made with `conversion/`, adapted from [onnx-community/laya-ONNX](https://huggingface.co/onnx-community/laya-ONNX)
  (Apache-2.0).

## Training

The encoder and decision head were fine-tuned for three epochs using Laya's RLCD trainer
on an Apple M4. The run used 5,600 training rows and reserved 400 training-split rows
for temperature fitting. The scores above come from the separate test splits.

## Quickstart

Install the runtime with `pip install laya==0.4.26`.

```python
import json

import laya
from huggingface_hub import hf_hub_download

data = hf_hub_download(
    "Lucasgitguy-co/spot-snake-decisions-v0.2",
    "challenge_test.jsonl",
    repo_type="dataset",
)
with open(data, encoding="utf-8") as stream:
    example = json.loads(next(stream))

model = laya.load("Lucasgitguy-co/spot-snake-laya-multilingual-v0.1")
answer = model.predict(example["state"], example["questions"], min_confidence=0)
print(answer["answers"]["move"]["choice"])
```
