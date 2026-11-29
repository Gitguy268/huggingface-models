---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/NVIDIA-NemotronLabs-RE-USE
base_model_relation: quantized
pipeline_tag: audio-to-audio
library_name: audio.cpp
tags:
- speech-enhancement
- denoising
- dereverberation
- declipping
- bandwidth-extension
- mamba
- distillation
- gguf
- audio.cpp
datasets:
- JacobLinCool/VoiceBank-DEMAND-16k
language:
- en
---

# RE-USE Lite GGUF (4 blocks)

RE-USE Lite is an **unofficial, distilled student** of
[NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), a universal speech
enhancement model (noise, reverb, clipping, bandwidth loss; 8 to 48 kHz input; quality measured at 8 and 16 kHz,
other rates checked only for agreement between formats). The student keeps the
teacher's encoder and decoders and **4 of its 30 TFMamba blocks**, then was trained on a cloud GPU
(Modal, NVIDIA L4) to match the teacher's output. It is not affiliated with or endorsed by NVIDIA.

> **Release gate: FAILED.** The student is faster but loses too much quality against the teacher, most of all on
> the degraded set (reverb, low-pass, clipping). It is published as-is so the result can be inspected; for quality,
> use the teacher.
>
> | Rule (set before training) | Measured (ratio to teacher) | Result |
> |---|---|---|
> | Every score at least 95% of the teacher's on vbd16 | PESQ 0.915 below | **FAIL** |
> | Every score at least 95% of the teacher's on vbd8 | PESQ 0.939 below | **FAIL** |
> | Every score at least 95% of the teacher's on degraded | PESQ 0.783, ESTOI 0.873, OVRL 0.945 below | **FAIL** |
> | At least 5x faster at 16 kHz | 5.51x | pass |


| Version | Repo |
|---|---|
| PyTorch (safetensors) | [Lucasgitguy-co/RE-USE-Lite](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite) |
| MLX (Apple silicon) | [Lucasgitguy-co/RE-USE-Lite-MLX](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-MLX) |
| GGUF (audio.cpp) | [Lucasgitguy-co/RE-USE-Lite-GGUF](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-GGUF) |
| Browser (WebGPU) | [https://lucasgitguy-co-re-use-lite-web.static.hf.space/](https://lucasgitguy-co-re-use-lite-web.static.hf.space/) ([Space page](https://huggingface.co/spaces/Lucasgitguy-co/RE-USE-Lite-web)) |

## Files

| File | Type | Notes |
|---|---|---|
| `re-use-lite-f32.gguf` | F32 | recommended |
| `re-use-lite-f16.gguf` | F16 | half size; passed the same check (> 30 dB vs PyTorch) |

Q8_0 was tried and left out: it drifted too far from the PyTorch output (about 25 to 35 dB).

## Use (audio.cpp)

Stock audio.cpp only loads RE-USE with exactly 30 blocks, so this needs audio.cpp at commit
`a6e32214e762aca6126eb7206a5497f11d064303` plus the 5-line `audiocpp-reuse-depth.patch` in this repo:

```bash
git clone https://github.com/0xShug0/audio.cpp && cd audio.cpp
git checkout a6e32214e762aca6126eb7206a5497f11d064303 && git submodule update --init --recursive
git apply /path/to/audiocpp-reuse-depth.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=reuse
cmake --build build --target audiocpp_cli -j 8
build/bin/audiocpp_cli --task s2s --family reuse --model re-use-lite-f32.gguf --backend cpu \
  --audio noisy.wav --out enhanced.wav
```

The GGUF embeds its config. Input 8 to 48 kHz; output keeps rate, channels and length.

## Results

| Set | Metric | Noisy | Teacher (30 blocks) | **RE-USE Lite** | Ratio |
|---|---|---:|---:|---:|---:|
| VoiceBank-DEMAND test, 16 kHz | PESQ WB | 1.971 | 3.083 | **2.822** | 0.915 |
| VoiceBank-DEMAND test, 16 kHz | ESTOI | 0.787 | 0.890 | **0.865** | 0.972 |
| VoiceBank-DEMAND test, 16 kHz | SI-SDR (dB) | 8.445 | 19.152 | **18.425** | 0.962 |
| VoiceBank-DEMAND test, 16 kHz | DNSMOS OVRL | 2.697 | 3.291 | **3.227** | 0.980 |
| VoiceBank-DEMAND test, 16 kHz | DNSMOS SIG | 3.346 | 3.544 | **3.501** | 0.988 |
| VoiceBank-DEMAND test, 16 kHz | DNSMOS BAK | 3.126 | 4.104 | **4.054** | 0.988 |
| same, 8 kHz | PESQ NB | 2.946 | 3.907 | **3.668** | 0.939 |
| same, 8 kHz | ESTOI | 0.786 | 0.887 | **0.862** | 0.972 |
| same, 8 kHz | SI-SDR (dB) | 8.443 | 19.086 | **18.493** | 0.969 |
| same, 8 kHz | DNSMOS OVRL | 2.050 | 2.269 | **2.262** | 0.997 |
| same, 8 kHz | DNSMOS SIG | 2.549 | 2.494 | **2.506** | 1.004 |
| same, 8 kHz | DNSMOS BAK | 2.541 | 3.741 | **3.708** | 0.991 |
| same + reverb/low-pass/clipping | PESQ WB | 1.392 | 2.546 | **1.994** | 0.783 |
| same + reverb/low-pass/clipping | ESTOI | 0.471 | 0.811 | **0.708** | 0.873 |
| same + reverb/low-pass/clipping | SI-SDR (dB) | -7.794 | 3.860 | **0.537** | 0.139 |
| same + reverb/low-pass/clipping | DNSMOS OVRL | 1.913 | 3.289 | **3.109** | 0.945 |
| same + reverb/low-pass/clipping | DNSMOS SIG | 2.346 | 3.540 | **3.395** | 0.959 |
| same + reverb/low-pass/clipping | DNSMOS BAK | 2.253 | 4.117 | **4.033** | 0.980 |

Speed (PyTorch, Apple M4 GPU, whole test set, same code and device for both): **5.51x faster at 16 kHz** (vbd16 5.51x, vbd8 6.33x, degraded 12.43x). The gate requires at least 5x at 16 kHz; at 8 kHz the fixed encoder/decoder cost weighs more, so the speed-up there can be just under 5x. Parameters: 2,382,659 vs 9,607,747 (4.0x smaller).

Each format was run on the same 9 clips (8, 16, 44.1 and 48 kHz) and compared with the PyTorch model on CPU (SI-SDR; higher is closer):

| Format | Worst file | Mean |
|---|---:|---:|
| mlx | 51.1 dB | 66.9 dB |
| gguf-re-use-lite-f32 | 61.6 dB | 70.9 dB |
| gguf-re-use-lite-f16 | 58.6 dB | 63.2 dB |
| browser | 59.5 dB | 69.1 dB |

## Limits

- Distillation data is VoiceBank-DEMAND (English read speech) with added reverb, low-pass and clipping, so
  other languages, singing and very noisy field recordings are less tested than in the teacher.
- Offline only (bidirectional): not for live streaming. Overlapping speakers may be suppressed.
- Speed numbers come from the PyTorch port with a pure-PyTorch Mamba (no CUDA `mamba_ssm`).

## How it was made

1. Student = teacher encoder + both decoders + TFMamba blocks ? (evenly spaced).
2. Teacher outputs on 2 random 24,000-sample crops per VoiceBank-DEMAND training clip, at 8/16/24/48 kHz, with
   synthetic reverb, low-pass and clipping added (code: [Gitguy268/re-use-lite](https://github.com/Gitguy268/re-use-lite)).
3. Loss: SEMamba-style magnitude, anti-wrapped phase, complex, time and consistency terms against the teacher,
   plus 0.3x the same against clean speech where valid. AdamW, cosine schedule, ? steps, batch ?.
4. Release gate, set before training: every PESQ/ESTOI/DNSMOS score at least 95% of the teacher's on all
   three sets, and at least 5x faster at 16 kHz (PyTorch, Apple M4 GPU). It **failed** on quality (see the top of this card).

## License

OpenMDW-1.1, as the teacher. See `LICENSE` (with NVIDIA's copyright notice) and `NOTICE` (Apache-2.0 Mamba
port and audio.cpp, CC BY 4.0 VoiceBank-DEMAND).

## Citation

Please cite the RE-USE papers (from NVIDIA's model card):

```bibtex
@article{fu2026rethinking,
  title={Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement},
  author={Fu, Szu-Wei and Chao, Rong and Yang, Xuesong and Huang, Sung-Feng and Zezario, Ryandhimas E and Nasretdinov, Rauf and Juki{\'c}, Ante and Tsao, Yu and Wang, Yu-Chiang Frank},
  journal={arXiv preprint arXiv:2603.02641},
  year={2026}
}

@article{fu2026one,
  title={One Model, Many Latencies: Universal Speech Enhancement for Diverse Real-Time Applications},
  author={Fu, Szu-Wei and Chao, Rong and Yang, Xuesong and Huang, Sung-Feng and Juki{\'c}, Ante and Tsao, Yu and Wang, Yu-Chiang Frank},
  journal={arXiv preprint arXiv:2606.25621},
  year={2026}
}
```
