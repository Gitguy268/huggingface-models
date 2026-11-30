---
license: apache-2.0
language:
- en
base_model:
- Lucasgitguy-co/Turbo-Kev-Dictate-1.4B
pipeline_tag: automatic-speech-recognition
tags:
- gguf
- llama.cpp
- dictation
- speech-to-text
- ultravox
---

<div align="center">

# Turbo-Kev-Dictate-1.4B-GGUF

GGUF files of [Turbo-Kev-Dictate-1.4B](https://huggingface.co/Lucasgitguy-co/Turbo-Kev-Dictate-1.4B) for llama.cpp: speech in, clean text out.

</div>

> **Release gate: FAILED** (G2_fleurs-en-test, G3, G5). On the held-out tests the fused model is worse than plain
> Whisper-turbo on clean read speech (FLEURS 8.81 vs 5.74 WER) and
> on long recordings (30.85 vs 11.64), and it transcribes only 64.95% of
> dictated questions instead of answering them. It does remove fillers (G1 passes). It is published as-is so the
> result can be inspected; for dictation, Whisper-turbo followed by the text cleanup is the safer choice.


## Files

| File | Size | What |
|---|---:|---|
| `Turbo-Kev-Dictate-BF16.gguf` | 1,558 MB | text model, BF16 (reference) |
| `Turbo-Kev-Dictate-Q8_0.gguf` | 834 MB | text model, Q8_0 |
| `Turbo-Kev-Dictate-Q6_K.gguf` | 647 MB | text model, Q6_K |
| `Turbo-Kev-Dictate-Q5_K_M.gguf` | 593 MB | text model, Q5_K_M **recommended** |
| `mmproj-Turbo-Kev-Dictate-f16.gguf` | 1,367 MB | audio encoder + projector, f16 |
| `mmproj-Turbo-Kev-Dictate-q8_0.gguf` | 736 MB | audio encoder + projector, q8_0 **recommended** |
| `Turbo-Kev-Dictate-bundle.gguf` | 1,328 MB | one-file bundle of the recommended pair (Turbo-Kev-Dictate-Q5_K_M.gguf + mmproj-Turbo-Kev-Dictate-q8_0.gguf) |

Use one text model **and** one mmproj. The recommended pair is `Turbo-Kev-Dictate-Q5_K_M.gguf` + `mmproj-Turbo-Kev-Dictate-q8_0.gguf`: the smallest that passes the
quant rule below.

## Run it

```bash
brew install llama.cpp            # or a llama.cpp build from ggml-org/llama.cpp
hf download Lucasgitguy-co/Turbo-Kev-Dictate-1.4B-GGUF Turbo-Kev-Dictate-Q5_K_M.gguf mmproj-Turbo-Kev-Dictate-q8_0.gguf --local-dir turbo-kev

# speech -> clean text (wav, mp3 or flac)
llama-mtmd-cli -m turbo-kev/Turbo-Kev-Dictate-Q5_K_M.gguf --mmproj turbo-kev/mmproj-Turbo-Kev-Dictate-q8_0.gguf --audio recording.wav -p "Transcribe." --temp 0

# a server (OpenAI-style /v1/chat/completions; send the audio as an input_audio part, then "Transcribe.")
llama-server -m turbo-kev/Turbo-Kev-Dictate-Q5_K_M.gguf --mmproj turbo-kev/mmproj-Turbo-Kev-Dictate-q8_0.gguf --jinja -c 8192 --temp 0

# text mode: send a pasted transcript as the user message (no audio) to the same server, and it comes back cleaned
```

### The one-file bundle

`Turbo-Kev-Dictate-bundle.gguf` holds the recommended pair, byte for byte. llama.cpp cannot load it directly (it needs a text
model and an mmproj; a merged file fails with "wrong number of tensors"), so unpack it first:

```bash
python3 gguf_bundle.py unpack Turbo-Kev-Dictate-bundle.gguf -o turbo-kev     # standard library only; checks each file's sha256
```

## Quant scores

Each text quant was scored with the f16 mmproj through llama-server on the full test sets. A quant ships when (vs BF16 + f16 mmproj, which itself fails gates): no gate that BF16 passes fails, and G1/G2 WERs are within 0.5 points of BF16.
Quants were tried from large to small and the search stopped at the first failure.

| Text model | Size | G1 dis WER | G2 FLEURS | G2 LibriSpeech | G3 kept | Ships |
|---|---:|---:|---:|---:|---:|---|
| BF16 | 1558 MB | 6.37 | 8.81 | 3.42 | 64.95% | yes |
| Q8_0 | 834 MB | 6.35 | 8.79 | 3.36 | 64.95% | yes |
| Q6_K | 647 MB | 6.33 | 8.85 | 3.42 | 65.98% | yes |
| Q5_K_M | 593 MB | 6.33 | 8.72 | 3.42 | 64.43% | yes |
| Q4_K_M | 542 MB | 8.28 | 9.24 | 3.44 | 63.4% | no (fails the rule) |

The q8_0 mmproj with `Q5_K_M`: G1 6.35, FLEURS 8.78, LibriSpeech 3.44: ships.

Gate definitions, the baselines and the limits are in the [main model card](https://huggingface.co/Lucasgitguy-co/Turbo-Kev-Dictate-1.4B).

## Licence

Apache-2.0 (`LICENSE`); the Whisper encoder inside the mmproj files is OpenAI's, MIT (`LICENSE-whisper-MIT.txt`).
See `NOTICE`.
