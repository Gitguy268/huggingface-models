---
license: mit
base_model: Lucasgitguy-co/LvW-Ming-TTS-0.5B
base_model_relation: quantized
pipeline_tag: text-to-speech
language: [zh, en, de, es, fr, ko, ja]
tags: [gguf, audio.cpp, text-to-speech, ming]
---

# LvW-Ming-TTS-0.5B GGUF

[Lucasgitguy-co/LvW-Ming-TTS-0.5B](https://huggingface.co/Lucasgitguy-co/LvW-Ming-TTS-0.5B) packaged for
[audio.cpp](https://github.com/0xShug0/audio.cpp) (family `ming3_tts`) with its
`tools/models/convert_ming3_tts_gguf.py` (audio.cpp a6e3221). Each file holds the Qwen backbone,
flow head, audio VAE, CAM++ speaker encoder, tokenizer and model spec. Output: 44.1 kHz mono.
audio.cpp supports only these two precisions for Ming.

> **Release gate: FAILED.** This fine-tune is not better than the base model on the held-out test.
> It is published as-is so the result can be inspected; for real use, the base model is the safer choice.
>
> | Rule (set before training) | Base | This model | Result |
> |---|---|---|---|
> | Mean error lower than base | 6.99% | 7.11% | **FAIL** |
> | Stop failures not higher | 2/420 | 3/420 | **FAIL** |
> | No language more than 10% (+0.5 pt) worse | | es worse | **FAIL** |

| File | Precision | Mean error (format check) | Check |
|---|---|---|---|
| `lvw-ming-tts-0.5b-bf16.gguf` | original bf16 precision | 18.05% | **FAIL** |
| `lvw-ming-tts-0.5b-q8_0.gguf` | Q8_0; bf16 stop head, f32 speaker encoder | 11.53% | **FAIL** |

Check rule: mean error at most 10% + 0.5 pt above the PyTorch model on the same sentences.

PyTorch on the same check: 9.62%. Format check: held-out en
(built-in voices) and zh (cloned) sentences on audio.cpp's CPU backend; the bf16 file was checked on
fewer sentences because it is slow on CPU (about 5 minutes per sentence on an M4 Air, against about
40 seconds for Q8_0). Use Q8_0 on CPU.

```bash
audiocpp_cli --family ming3_tts --task tts --backend cpu \
  --model lvw-ming-tts-0.5b-q8_0.gguf --voice-id US_Emma \
  --request-option template_name=ip --request-option language=en \
  --text "Good evening. The harbor is quiet tonight." --out speech.wav

audiocpp_cli --family ming3_tts --task clon --backend cpu \
  --model lvw-ming-tts-0.5b-q8_0.gguf --voice-ref reference.wav \
  --request-option reference_text="Words spoken in the reference." \
  --request-option language=en --text "Please leave the lamp beside the window." --out clone.wav
```

Tested on the CPU backend only (the Metal build needs the full Xcode Metal compiler).

## Responsible use

Inherited from the base model: voice cloning and built-in voices are for research and
legitimate creative use. Do not impersonate a real person without consent, deceive, or break
the law. Label synthetic speech as synthetic where it could be mistaken for a real recording.

## License

MIT.
