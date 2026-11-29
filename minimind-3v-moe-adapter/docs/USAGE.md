# Step-by-step usage — minimind-3v-moe-adapter

Updated 2026-11-02. Format: **PEFT LoRA adapter for MiniMind-3V MoE**. The commands below are specific to this repository.

Install Python 3.13 (or adapt the interpreter command to Python 3.11/3.12) and Git first.
Start in a new empty directory. Windows commands use PowerShell; Linux/macOS commands use a POSIX shell.
These examples invoke the virtual environment directly, so activation and PowerShell execution-policy changes are unnecessary.
Place your input image, when required, in this directory as `image.png`.

**Validation:** configuration, artifact names and runtime interfaces were inspected. These are usage recipes,
not new full-weight inference benchmarks on Windows/Linux/macOS. Existing smoke-test evidence remains in the model card.
Download only one variant at a time; model weight size is not the total runtime memory requirement.

## Source and base-model status

The publisher identified [jingyaogong/minimind-v](https://github.com/jingyaogong/minimind-v) as the implementation on 2026-11-02.
This guide pins that implementation to `041d528e037a8a373c3c8aa7278a3ba3bd26b6dc` and uses the upstream MoE family checkpoint
`jingyaogong/minimind-3v-moe` at `2a58e50e0eb15a3b2d35a01597373ff0e618b049` as a **compatibility candidate**.
The source link alone does not recover the exact checkpoint used during the original adapter training.
The adapter's `base_model_name_or_path` and `revision` therefore remain unchanged rather than being filled with guessed provenance.

The loader restores the adapter's saved `vision_proj` as well as its LoRA tensors. The separate
`jingyaogong/siglip2-base-p32-256-ve` encoder is required. These commands are a concrete loading recipe,
but full-weight adapter/base compatibility and inference quality have not been verified in this documentation update.
Stop if PEFT reports missing adapter keys or incompatible shapes; do not suppress the errors or substitute the dense MiniMind base.

## Windows

1. Install Git and Python, then create the environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision "transformers>=5.21.0" "peft>=0.21.2" pillow huggingface_hub
```

2. Fetch the source, adapter, base candidate and vision encoder.

```powershell
git clone https://github.com/jingyaogong/minimind-v.git
git -C minimind-v checkout 041d528e037a8a373c3c8aa7278a3ba3bd26b6dc
.\.venv\Scripts\hf.exe download Lucasgitguy-co/minimind-3v-moe-adapter --local-dir adapter
.\.venv\Scripts\hf.exe download jingyaogong/minimind-3v-moe --revision 2a58e50e0eb15a3b2d35a01597373ff0e618b049 --local-dir base --include "*.json" --include "*.jinja" --include "*.py" --include "*.bin"
.\.venv\Scripts\hf.exe download jingyaogong/siglip2-base-p32-256-ve --local-dir vision
```

3. Place `image.png` in this directory and try the CPU loading recipe.

```powershell
.\.venv\Scripts\python.exe adapter/examples/run_minimind_adapter.py --source minimind-v --base base --vision vision --adapter adapter --image image.png --device cpu
```
## Linux

1. Install Git and Python, then create the environment.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision "transformers>=5.21.0" "peft>=0.21.2" pillow huggingface_hub
```

2. Fetch the source, adapter, base candidate and vision encoder.

```bash
git clone https://github.com/jingyaogong/minimind-v.git
git -C minimind-v checkout 041d528e037a8a373c3c8aa7278a3ba3bd26b6dc
.venv/bin/hf download Lucasgitguy-co/minimind-3v-moe-adapter --local-dir adapter
.venv/bin/hf download jingyaogong/minimind-3v-moe --revision 2a58e50e0eb15a3b2d35a01597373ff0e618b049 --local-dir base --include "*.json" --include "*.jinja" --include "*.py" --include "*.bin"
.venv/bin/hf download jingyaogong/siglip2-base-p32-256-ve --local-dir vision
```

3. Place `image.png` in this directory and try the CPU loading recipe.

```bash
.venv/bin/python adapter/examples/run_minimind_adapter.py --source minimind-v --base base --vision vision --adapter adapter --image image.png --device cpu
```
## macOS

1. Install Git and Python, then create the environment.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision "transformers>=5.21.0" "peft>=0.21.2" pillow huggingface_hub
```

2. Fetch the source, adapter, base candidate and vision encoder.

```bash
git clone https://github.com/jingyaogong/minimind-v.git
git -C minimind-v checkout 041d528e037a8a373c3c8aa7278a3ba3bd26b6dc
.venv/bin/hf download Lucasgitguy-co/minimind-3v-moe-adapter --local-dir adapter
.venv/bin/hf download jingyaogong/minimind-3v-moe --revision 2a58e50e0eb15a3b2d35a01597373ff0e618b049 --local-dir base --include "*.json" --include "*.jinja" --include "*.py" --include "*.bin"
.venv/bin/hf download jingyaogong/siglip2-base-p32-256-ve --local-dir vision
```

3. Place `image.png` in this directory and try the CPU loading recipe.

```bash
.venv/bin/python adapter/examples/run_minimind_adapter.py --source minimind-v --base base --vision vision --adapter adapter --image image.png --device cpu
```

On an NVIDIA machine with a compatible CUDA PyTorch installation, `--device cuda` is an optional path. On Apple Silicon, `--device mps` is experimental for this source implementation. Neither device path was validated with this adapter here. The CPU recipe uses FP32 to avoid relying on half-precision CPU operators.

## Output and troubleshooting

If a model architecture is unrecognized, check the runtime/version in this guide before changing model files.
If memory runs out, reduce input image size or context/output length, or use the corresponding quantized format where one exists.
Generated Mermaid must be syntax-checked and rendered; model or variant names are not accuracy rankings.

The model's existing [license](../LICENSE) and attribution continue to apply. This documentation update does not relicense weights.
Reference artifact revision inspected: `9138b4544fa097ca9f6cb38c223f99dbdafa36a3`. No weights were changed by this update.

Sources: [publisher-supplied implementation](https://github.com/jingyaogong/minimind-v), [upstream evaluation code](https://github.com/jingyaogong/minimind-v/blob/041d528e037a8a373c3c8aa7278a3ba3bd26b6dc/eval_vlm.py), [MoE base family](https://huggingface.co/jingyaogong/minimind-3v-moe).
