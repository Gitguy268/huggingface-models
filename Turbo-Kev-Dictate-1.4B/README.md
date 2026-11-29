---
license: apache-2.0
language:
- en
base_model:
- openai/whisper-large-v3-turbo
- Qwen/Qwen3.5-0.8B-Base
- jaredpalmer/kev-0.8b
pipeline_tag: automatic-speech-recognition
tags:
- dictation
- speech-to-text
- disfluency-removal
- ultravox
- whisper
- qwen3.5
- llama.cpp
datasets:
- Lucasgitguy-co/turbo-kev-dictate-data
- amaai-lab/DisfluencySpeech
- google/fleurs
- facebook/voxpopuli
---

<div align="center">

# Turbo-Kev-Dictate-1.4B

Speech in, clean text out, in one network: Whisper-large-v3-turbo's encoder hears, Kev-0.8B writes, and the ums,
repeats and false starts are gone. It also cleans a transcript you paste in as text.

[Run it](#run-it) · [Results](#results) · [How it works](#how-it-works) · [Limits](#limits) · [GGUF](https://huggingface.co/Lucasgitguy-co/Turbo-Kev-Dictate-1.4B-GGUF) · [Data](https://huggingface.co/datasets/Lucasgitguy-co/turbo-kev-dictate-data)

</div>

> **Release gate: FAILED** (G2_fleurs-en-test, G3, G5). On the held-out tests the fused model is worse than plain
> Whisper-turbo on clean read speech (FLEURS 8.81 vs 5.74 WER) and
> on long recordings (30.85 vs 11.64), and it transcribes only 64.95% of
> dictated questions instead of answering them. It does remove fillers (G1 passes). It is published as-is so the
> result can be inspected; for dictation, Whisper-turbo followed by the text cleanup is the safer choice.


Real outputs on held-out test recordings:

| raw Whisper-turbo | Turbo-Kev-Dictate |
|---|---|
| Well, I don't want to. I don't want this to be a unilateral conversation, but yes, we do. | I don't want this to be a unilateral conversation, but yes, we do. |
| Because women are in every field now. I mean, I can't think of a field that they're not involved in. | Because women are in every field now, I can't think of a field that they're not involved in. |
| Yeah, I think it's getting better, not worse. Well, I should probably get back to my job. Heh. | Yeah, I think it's getting better, not worse. I should probably get back to my job. |
| Other than that, he got scared to death. If you shut that door, he goes into hiding. | Other than that, he gets scared to death. If you shut that door, he goes into hiding. |
| Tell me the difference between object-oriented and functional programming? | Tell me the difference between object-oriented and functional programming? |

## Run it

The GGUF repository has the files for llama.cpp: a text model and an `mmproj` file (the audio encoder and projector).
llama.cpp needs both; a single merged GGUF does not load (llama.cpp 1.0.0: "wrong number of tensors"), so the
one-file download is a bundle that `gguf_bundle.py unpack` turns back into the pair.

```bash
brew install llama.cpp            # or a llama.cpp build from ggml-org/llama.cpp
hf download Lucasgitguy-co/Turbo-Kev-Dictate-1.4B-GGUF Turbo-Kev-Dictate-Q5_K_M.gguf mmproj-Turbo-Kev-Dictate-q8_0.gguf --local-dir turbo-kev

# speech -> clean text (wav, mp3 or flac)
llama-mtmd-cli -m turbo-kev/Turbo-Kev-Dictate-Q5_K_M.gguf --mmproj turbo-kev/mmproj-Turbo-Kev-Dictate-q8_0.gguf --audio recording.wav -p "Transcribe." --temp 0

# a server (OpenAI-style /v1/chat/completions; send the audio as an input_audio part, then "Transcribe.")
llama-server -m turbo-kev/Turbo-Kev-Dictate-Q5_K_M.gguf --mmproj turbo-kev/mmproj-Turbo-Kev-Dictate-q8_0.gguf --jinja -c 8192 --temp 0

# text mode: send a pasted transcript as the user message (no audio) to the same server, and it comes back cleaned
```

This repository holds the source weights in the Ultravox layout (`config.json` + `model.safetensors` with
`audio_tower.*` and `multi_modal_projector.*`, and the text model in `text/`). llama.cpp's `convert_hf_to_gguf.py`
converts it (`text/` for the text model, the repository root with `--mmproj` for the projector). `text/` also loads
on its own in transformers as a Qwen3.5 model for text-mode cleanup.

## Results

Scored through llama-server on the BF16 text model + f16 mmproj, greedy. WER in %, lower is better.

| Check | raw Whisper-turbo | Whisper → Kev-text (cascade) | **Turbo-Kev-Dictate (fused)** | Rule | Result |
|---|---:|---:|---:|---|---|
| G1 DisfluencySpeech test (250), WER vs clean transcript | 10.31 | 5.49 | **6.37** | ≥ 25% below raw Whisper | pass (38.21% lower) |
| G2 FLEURS en test (350), WER | 5.74 | 5.74 | **8.81** | ≤ raw Whisper + 2.0 | **FAIL** |
| G2 LibriSpeech test-clean (300), WER | 1.85 | 2.10 | **3.42** | ≤ raw Whisper + 2.0 | pass |
| G3 spoken questions/commands (194), % transcribed not answered | 46.39 | – | **64.95** | ≥ 98%, none 1.3x longer | **FAIL** |
| G5 long recordings (6 × 75-81 s), WER | 11.64 | – | **30.85** | ≤ FLEURS WER + 3 | **FAIL** |

- G1 counts fillers as words (a model that keeps "uh" loses points); G2 and G5 use Whisper's English normaliser.
- Raw Whisper-turbo is oxide-lab's whisper.cpp q8_0 GGUF with beam 5, the same model that wrote the training
  transcripts. The cascade runs this model's text mode on those transcripts.
- Other languages are not supported: on 238 FLEURS clips in 24 other languages the WER is 113.79.
- A 30-clip subset scored with the PyTorch model directly (not llama.cpp): dis 5.82, FLEURS 14.16, prompts kept 66.67%.
- Parity: the PyTorch pipeline and llama.cpp agree (prompt tokens identical, the same number of audio tokens, projector output cosine ≥ 0.999 on CPU, the same greedy tokens wherever llama.cpp is confident): pass.

GGUF quants are scored with the same checks; see the [GGUF repository](https://huggingface.co/Lucasgitguy-co/Turbo-Kev-Dictate-1.4B-GGUF).

## How it works

```
audio ─► Whisper-large-v3-turbo encoder (frozen) ─► stack 8 frames ─► SwiGLU projector (trained) ─► Kev-text ─► clean text
         30 s windows, 1500 frames each             187 tokens / 30 s                                 ▲
                                                    "<system> <user> [audio tokens] Transcribe." ─────┘
```

| Part | Parameters | Trained here | Licence |
|---|---:|---|---|
| Whisper-large-v3-turbo encoder | 637M | no (frozen) | MIT |
| projector (RMSNorm, SwiGLU 10240→4096→2048, RMSNorm, 2048→1024) | 44M | yes, stage 2 | Apache-2.0 |
| Kev-text: Qwen3.5-0.8B-Base + Kev-0.8B LoRA + a cleanup LoRA, merged | 752M | cleanup LoRA, stage 1 | Apache-2.0 |
| **total** | **1.43B** | | |

This is the Ultravox recipe (Fixie's ultravox-v0_5 uses the same encoder), so llama.cpp runs it with its existing
Ultravox support. Kev-0.8B is a classifier (a LoRA plus a pointer head on Qwen3.5-0.8B-Base); its LoRA is kept, its
pointer head is not used. Kev's own skill (the `/v1/systemone` classifier) is not part of this model.

1. **Teacher transcripts.** oxide-lab's whisper.cpp q8_0 GGUF of Whisper-large-v3-turbo transcribed every training
   clip (q8_0 because smaller quants lost accuracy: 5.21 vs q4_k 5.54 WER on 149 FLEURS dev clips).
2. **Targets.** DisfluencySpeech: the teacher's own words minus the fillers and restarts the human annotation marks
   (only deletions, never words the teacher did not hear). Fluent speech (FLEURS, VoxPopuli, LibriSpeech): the
   teacher transcript without bare uh/um. Spoken questions and commands: the question itself, never an answer.
3. **Stage 1, text.** A LoRA (r16) on Kev-merged learns transcript → clean text (6,414 pairs), then is merged.
4. **Stage 2, audio.** Only the projector trains (23,449 clips, one pass), with the encoder and Kev-text
   frozen. Loss: cross-entropy on the clean target plus KL to Kev-text reading the teacher transcript as text, so the
   audio path learns to behave like the text path. 5% of the steps use 31-90 s recordings (several windows).

Stage 2 (the projector) was trained on a cloud GPU (Modal); everything else ran on a MacBook Air M4 with 16 GB. The code and every command are in `code/` (start with `code/GUIDE.md`).

## Limits

- English only. Other languages come out as poor English or garbled text.
- Trained on about 23,449 clips, far less audio than Whisper or Ultravox saw: rare words, accents and noisy
  recordings are where it loses to plain Whisper first.
- It deletes; it is not meant to rephrase. It can still drop a word that was meant, or keep a filler.
- A dictated question is written down, not answered, in 64.95% of the held-out prompts.
- llama.cpp cuts audio into 30 s windows and drops a final window shorter than llama.cpp's minimum; very long
  recordings are best split at pauses.

## Licence

Apache-2.0 (`LICENSE`) for the projector, the merged text model and the code. The Whisper encoder weights are
OpenAI's, MIT (`LICENSE-whisper-MIT.txt`). Data licences are in `NOTICE` and the dataset card.
