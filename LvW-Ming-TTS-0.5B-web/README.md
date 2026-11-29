---
license: mit
base_model: Lucasgitguy-co/LvW-Ming-TTS-0.5B
base_model_relation: quantized
pipeline_tag: text-to-speech
library_name: fusor-ai
tags: [webassembly, wasm, on-device, text-to-speech, ming]
---

# LvW-Ming-TTS-0.5B, compiled for the browser

[Lucasgitguy-co/LvW-Ming-TTS-0.5B](https://huggingface.co/Lucasgitguy-co/LvW-Ming-TTS-0.5B) compiled into a
[fusor-ai](https://github.com/fusor-rs/fusor-ai) bundle for the
[ming-wasm](https://github.com/fusor-rs/ming-wasm) runtime: `mix` profile (4-bit LLM layers and VAE
decoder, 7-bit flow head, aggregator and embeddings). `manifest.json` lists every tensor and part
with its BLAKE3 hash.

**Try it in the browser:** open
<https://ming-wasm.fusor.build/?model=https://huggingface.co/Lucasgitguy-co/LvW-Ming-TTS-0.5B-web/resolve/main/>
(the public ming-wasm page with this bundle instead of the original). The model runs on your CPU in
WebAssembly; nothing you type leaves the page.

Built with the `ming compile` CLI of ming-wasm `7252aa5` (fusor-ai 0.1.2), which writes bundle
format 1, the format the hosted page reads. Newer ming-wasm builds (fusor-ai 0.1.3+) read only
format 2; compile your own with `ming compile <checkpoint> <out> --profile mix` from that version
if you self-host a newer runtime.


> **Release gate: FAILED.** This fine-tune is not better than the base model on the held-out test.
> It is published as-is so the result can be inspected; for real use, the base model is the safer choice.
>
> | Rule (set before training) | Base | This model | Result |
> |---|---|---|---|
> | Mean error lower than base | 6.99% | 7.11% | **FAIL** |
> | Stop failures not higher | 2/420 | 3/420 | **FAIL** |
> | No language more than 10% (+0.5 pt) worse | | es worse | **FAIL** |

Format check **FAILED** (rule: mean error at most 10% + 0.5 pt above the PyTorch model on the same sentences), native `ming say` with the same runtime code: 30 held-out en/zh sentences,
mean error 8.23% vs 6.91% for the PyTorch model.

This is not a PyTorch or safetensors checkpoint: it only loads in the ming-wasm runtime.

## Responsible use

Inherited from the base model: voice cloning and built-in voices are for research and
legitimate creative use. Do not impersonate a real person without consent, deceive, or break
the law. Label synthetic speech as synthetic where it could be mistaken for a real recording.

## License

MIT.
