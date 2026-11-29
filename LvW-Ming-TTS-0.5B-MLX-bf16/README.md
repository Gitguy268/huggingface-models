---
license: mit
base_model: Lucasgitguy-co/LvW-Ming-TTS-0.5B
base_model_relation: finetune
pipeline_tag: text-to-speech
library_name: mlx-audio
language: [zh, en, de, es, fr, ko, ja]
tags: [mlx, mlx-audio, text-to-speech, voice-cloning, ming]
---

# LvW-Ming-TTS-0.5B MLX (bf16)

[Lucasgitguy-co/LvW-Ming-TTS-0.5B](https://huggingface.co/Lucasgitguy-co/LvW-Ming-TTS-0.5B) converted for
[mlx-audio](https://github.com/Blaizzy/mlx-audio) with `mlx_audio.convert` (mlx-audio 0.6.6), bfloat16 (unchanged weights).
`campplus.safetensors` is the speaker encoder converted with mlx-audio's own converter.

> **Release gate: FAILED.** This fine-tune is not better than the base model on the held-out test.
> It is published as-is so the result can be inspected; for real use, the base model is the safer choice.
>
> | Rule (set before training) | Base | This model | Result |
> |---|---|---|---|
> | Mean error lower than base | 6.99% | 7.11% | **FAIL** |
> | Stop failures not higher | 2/420 | 3/420 | **FAIL** |
> | No language more than 10% (+0.5 pt) worse | | es worse | **FAIL** |

Format check **FAILED** (rule: mean error at most 10% + 0.5 pt above the PyTorch model on the same sentences): 30 held-out en/zh sentences, mean error 8.90% vs
6.91% for the PyTorch model (same sentences and voices).

```bash
pip install -U "mlx-audio>=0.6.1"
mlx_audio.tts.generate --model Lucasgitguy-co/LvW-Ming-TTS-0.5B-MLX-bf16 --voice US_Emma \
  --text "The evening wind blew in from the mountain pass."
# voice cloning: --ref_audio reference.wav --ref_text "Exact transcript of reference.wav."
# other languages: --lang_code de|es|fr|ko|ja
```

mlx-audio 0.6.0 and earlier load the model but say the wrong words; use 0.6.1 or later.
mlx-audio limits that apply: CAM++ speaker embeddings are not extracted automatically, and text
normalization is not ported (write numbers as words).

## Responsible use

Inherited from the base model: voice cloning and built-in voices are for research and
legitimate creative use. Do not impersonate a real person without consent, deceive, or break
the law. Label synthetic speech as synthetic where it could be mistaken for a real recording.

## License

MIT.
