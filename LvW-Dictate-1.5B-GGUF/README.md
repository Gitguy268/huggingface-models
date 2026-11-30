---
license: other
license_name: cc-by-4.0-and-apache-2.0
license_link: https://huggingface.co/Lucasgitguy-co/LvW-Dictate-1.5B-GGUF/blob/main/NOTICE
language:
- en
- es
- fr
- de
- it
- pt
- nl
- pl
- ru
- uk
- ro
- cs
- sk
- bg
- hr
- sv
- da
- fi
- et
- lv
- lt
- hu
- sl
- mt
- el
base_model:
- Lucasgitguy-co/LvW-Dictate-1.5B
- FermionResearch/Phonon-2.5
library_name: gguf
pipeline_tag: automatic-speech-recognition
tags:
- gguf
- llama.cpp
- transcribe.cpp
- dictation
- parakeet
- k2-horizon
---

<div align="center">

# LvW-Dictate-1.5B (GGUF)

Phonon-2.5 speech recognition for transcribe.cpp + the LvW-Dictate cleanup model for llama.cpp, with one script that runs both.

[Run it](#run-it) · [Files](#files) · [Checks](#checks) · [Main model card](https://huggingface.co/Lucasgitguy-co/LvW-Dictate-1.5B)

</div>

LvW-Dictate is two models run one after the other: [Phonon-2.5](https://huggingface.co/FermionResearch/Phonon-2.5) (0.6B) writes the transcript in 25 languages, and [LvW-Dictate-Cleanup-0.9B](https://huggingface.co/Lucasgitguy-co/LvW-Dictate-1.5B) removes the ums, repeats, false starts and self-corrections from English transcripts. They can't be one GGUF file, because no single runtime runs both a Parakeet speech model and a language model. This repository has both GGUFs and `dictate_gguf.py`, which pipes one into the other. The script needs only the Python standard library.

## Run it

```bash
brew install llama.cpp ffmpeg                       # llama-server + ffmpeg (or build them yourself)
git clone https://github.com/handy-computer/transcribe.cpp && cd transcribe.cpp \
  && git checkout 5700f127e38dd53c4735ea23ef743b4b538eacd4 \
  && cmake -B build && cmake --build build -j --target transcribe-cli && export PATH="$PWD/build/bin:$PATH" && cd ..
hf download Lucasgitguy-co/LvW-Dictate-1.5B-GGUF Phonon-2.5-Q8_0.gguf LvW-Dictate-Cleanup-0.9B-Q8_0.gguf dictate_gguf.py --local-dir .
python3 dictate_gguf.py recording.m4a --raw
```

`--asr` and `--cleanup` pick other files; `--json` prints the raw and cleaned text per file. Any audio ffmpeg can read works. Each GGUF also works on its own:

```bash
transcribe-cli -m Phonon-2.5-Q8_0.gguf speech-16k-mono.wav
llama-server -m LvW-Dictate-Cleanup-0.9B-Q8_0.gguf     # send the prompt format from dictate_gguf.py, greedy
```

When used on its own, Phonon-2.5 transcribes best with 0.25 s of silence in front of the audio. `dictate_gguf.py` adds it, as Fermion's own engine does.

## Files

| File | Size | Notes |
|---|---:|---|
| `Phonon-2.5-F16.gguf` | 1.26 GB | identical to the publisher's reference transcripts on all 118 test clips |
| **`Phonon-2.5-Q8_0.gguf`** | 0.74 GB | **recommended** |
| `Phonon-2.5-Q6_K.gguf` | 0.61 GB | |
| `Phonon-2.5-Q5_K_M.gguf` | 0.55 GB | |
| `Phonon-2.5-Q4_K_M.gguf` | 0.49 GB | more transcript drift (74% identical to F32) |
| `LvW-Dictate-Cleanup-0.9B-BF16.gguf` | 2.16 GB | full precision |
| **`LvW-Dictate-Cleanup-0.9B-Q8_0.gguf`** | 1.15 GB | **recommended** |
| `LvW-Dictate-Cleanup-0.9B-Q6_K.gguf` | 0.89 GB | |
| `LvW-Dictate-Cleanup-0.9B-Q5_K_M.gguf` | 0.77 GB | |
| `LvW-Dictate-Cleanup-0.9B-Q4_K_M.gguf` | 0.67 GB | |

## Checks

**Phonon-2.5.** Converted with transcribe.cpp's Parakeet converter (commit 5700f12, plus a Phonon-2.5 profile): the publisher's packed five-value/int6 weights are expanded to dense tensors, then quantized. No weights were trained. Measured on 118 clips (50 FLEURS English, 2 per other language, 20 DisfluencySpeech):

| File | Same transcript as the publisher's Transformers reference | English WER (50 FLEURS clips, with lead pad) |
|---|---:|---:|
| F32 | 117/118 (99.2%) | 7.43 |
| F16 | 118/118 | 7.43 |
| Q8_0 | 94.9% | 7.34 |
| Q6_K | 89.8% | 7.24 |
| Q5_K_M | 83.9% | 7.24 |
| Q4_K_M | 73.7% | 7.24 |

Fermion's own engine scored 7.24 on the same 50 clips. It matched the F16 transcripts exactly on 89% of the 118 clips; Fermion also applies a small repetition penalty.

**Cleanup model.** Converted with llama.cpp `convert_hf_to_gguf.py` and quantized with `llama-quantize`. Every file was run through the full test suite of the main model:

| File | Same greedy output as MLX (442 test inputs) | G1 DisfluencySpeech WER | G2 FLEURS / LibriSpeech WER | G3 prompts kept | Gates |
|---|---:|---:|---:|---:|---|
| BF16 | 98.4% | 7.14 | 6.50 / 1.91 | 99.0% | pass |
| Q8_0 | 98.6% | 7.16 | 6.50 / 1.93 | 99.0% | pass |
| Q6_K | 98.2% | 7.02 | 6.50 / 1.93 | 99.0% | pass |
| Q5_K_M | 98.0% | 7.12 | 6.50 / 1.93 | 99.0% | pass |
| Q4_K_M | 96.6% | 7.02 | 6.50 / 1.93 | 99.0% | pass |

For comparison, Phonon-2.5 alone scores 16.49 on G1, and 6.49 / 1.79 on G2.

**End to end.** `dictate_gguf.py` with both Q8_0 files on the same 118 clips (19 min of audio):

| | Result |
|---|---|
| DisfluencySpeech WER vs the clean transcript | 21.1 → 8.3 (the MLX pipeline also scores 8.3) |
| FLEURS English WER | 7.34 (MLX pipeline: 7.24) |
| Other-language clips returned untouched | 48/48 |
| Time on a MacBook Air M4, including model loading | 48 s |

Numbers: `eval/`.

## Licences

The `Phonon-2.5-*.gguf` files are CC-BY-4.0 (Fermion Research, derived from NVIDIA parakeet-tdt-0.6b-v3). The `LvW-Dictate-Cleanup-0.9B-*.gguf` files and `dictate_gguf.py` are Apache-2.0. NOTICE has the details and Fermion's notice.
