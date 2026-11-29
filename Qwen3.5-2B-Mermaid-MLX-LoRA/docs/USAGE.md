# Step-by-step usage — Qwen3.5-2B-Mermaid-MLX-LoRA

Updated 2026-11-02. Format: **MLX LoRA adapter**. The commands below are specific to this repository.

Install Python 3.13 (or adapt the interpreter command to Python 3.11/3.12) and Git first.
Start in a new empty directory. Windows commands use PowerShell; Linux/macOS commands use a POSIX shell.
These examples invoke the virtual environment directly, so activation and PowerShell execution-policy changes are unnecessary.
Place your input image, when required, in this directory as `image.png`.

**Validation:** configuration, artifact names and runtime interfaces were inspected. These are usage recipes,
not new full-weight inference benchmarks on Windows/Linux/macOS. Existing smoke-test evidence remains in the model card.
Download only one variant at a time; model weight size is not the total runtime memory requirement.

## macOS — Apple Silicon

1. Use an Apple Silicon Mac and install the pinned MLX-VLM implementation.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install huggingface_hub "mlx-vlm @ git+https://github.com/Blaizzy/mlx-vlm.git@4693cd0eaf022ae7ef61c6fdb55e17e6399879a7"
```

2. Download the model or adapter.

```bash
.venv/bin/hf download Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA --local-dir model
```

3. Place `image.png` in this directory and run.

```bash
.venv/bin/python model/examples/run_mlx_adapter.py --adapter model --image image.png
```

The script downloads `mlx-community/Qwen3.5-2B-4bit` at `674aaa7240b91e8012fcad5d791b7dfe5ba90207`, then restores the adapter metadata and tensors together. It does not treat the MLX adapter as PEFT.

## Windows

This exact MLX artifact has no validated Windows inference path in this release. Download/inspection commands are provided below; they do not make MLX weights compatible with PyTorch or llama.cpp.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install huggingface_hub
```
```powershell
.\.venv\Scripts\hf.exe download Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA --local-dir model
```

The unadapted Qwen base can run in other runtimes, but it does not include this Mermaid adapter. An MLX-to-PEFT conversion or a separately exported merged model is required; neither is published here.

## Linux

This exact MLX artifact has no validated Linux inference path in this release. Download/inspection commands are provided below; they do not make MLX weights compatible with PyTorch or llama.cpp.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install huggingface_hub
```
```bash
.venv/bin/hf download Lucasgitguy-co/Qwen3.5-2B-Mermaid-MLX-LoRA --local-dir model
```

The unadapted Qwen base can run in other runtimes, but it does not include this Mermaid adapter. An MLX-to-PEFT conversion or a separately exported merged model is required; neither is published here.

## Output and troubleshooting

If a model architecture is unrecognized, check the runtime/version in this guide before changing model files.
If memory runs out, reduce input image size or context/output length, or use the corresponding quantized format where one exists.
Generated Mermaid must be syntax-checked and rendered; model or variant names are not accuracy rankings.

The model's existing [license](../LICENSE) and attribution continue to apply. This documentation update does not relicense weights.
Reference artifact revision inspected: `cee38493e52de6da0ffec547df184e4f4f8d6817`. No weights were changed by this update.

Sources: [MLX-VLM](https://github.com/Blaizzy/mlx-vlm), [recorded adapter loader](https://github.com/Blaizzy/mlx-vlm/blob/4693cd0eaf022ae7ef61c6fdb55e17e6399879a7/mlx_vlm/trainer/common/model.py).
