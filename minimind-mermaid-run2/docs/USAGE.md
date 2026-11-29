# Step-by-step usage — minimind-mermaid-run2

Updated 2026-11-02. Format: **text model; epoch checkpoints**. The commands below are specific to this repository.

Install Python 3.13 (or adapt the interpreter command to Python 3.11/3.12) and Git first.
Start in a new empty directory. Windows commands use PowerShell; Linux/macOS commands use a POSIX shell.
These examples invoke the virtual environment directly, so activation and PowerShell execution-policy changes are unnecessary.
Place your input image, when required, in this directory as `image.png`.

**Validation:** configuration, artifact names and runtime interfaces were inspected. These are usage recipes,
not new full-weight inference benchmarks on Windows/Linux/macOS. Existing smoke-test evidence remains in the model card.
Download only one variant at a time; model weight size is not the total runtime memory requirement.

Select one epoch explicitly. `ep3` is an example, not a proven best checkpoint. This model does not accept images.

## Windows

1. Create an environment and install the runtime.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "transformers>=5.21.0" torch torchvision pillow huggingface_hub
```

2. Download the repository.

```powershell
.\.venv\Scripts\hf.exe download Lucasgitguy-co/minimind-mermaid-run2 --local-dir model --include "ep3/*" --include "examples/*" --include "README.md" --include "LICENSE"
```

3. Run inference. The reference command uses CPU/FP32; this can be slow and needs more RAM than the stored BF16/FP16 weights.

```powershell
.\.venv\Scripts\python.exe model/examples/run_text.py --model model/ep3 --device cpu
```
## Linux

1. Create an environment and install the runtime.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "transformers>=5.21.0" torch torchvision pillow huggingface_hub
```

2. Download the repository.

```bash
.venv/bin/hf download Lucasgitguy-co/minimind-mermaid-run2 --local-dir model --include "ep3/*" --include "examples/*" --include "README.md" --include "LICENSE"
```

3. Run inference. The reference command uses CPU/FP32; this can be slow and needs more RAM than the stored BF16/FP16 weights.

```bash
.venv/bin/python model/examples/run_text.py --model model/ep3 --device cpu
```
## macOS

1. Create an environment and install the runtime.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "transformers>=5.21.0" torch torchvision pillow huggingface_hub
```

2. Download the repository.

```bash
.venv/bin/hf download Lucasgitguy-co/minimind-mermaid-run2 --local-dir model --include "ep3/*" --include "examples/*" --include "README.md" --include "LICENSE"
```

3. Run inference. The reference command uses CPU/FP32; this can be slow and needs more RAM than the stored BF16/FP16 weights.

```bash
.venv/bin/python model/examples/run_text.py --model model/ep3 --device cpu
```

For NVIDIA GPUs, install the CUDA-enabled PyTorch build selected at [pytorch.org](https://pytorch.org/get-started/locally/) and change `--device cpu` to `--device cuda`. On Apple Silicon, `--device mps` is an experimental alternative for these full checkpoints. These model-specific GPU paths were not tested in this documentation update. Prefer the corresponding GGUF or MLX variant for lighter local inference when available.

## Output and troubleshooting

If a model architecture is unrecognized, check the runtime/version in this guide before changing model files.
If memory runs out, reduce input image size or context/output length, or use the corresponding quantized format where one exists.
Generated Mermaid must be syntax-checked and rendered; model or variant names are not accuracy rankings.

The model's existing [license](../LICENSE) and attribution continue to apply. This documentation update does not relicense weights.
Reference artifact revision inspected: `de0bbeb89a5ba83049c20ab0538a04906265bdf0`. No weights were changed by this update.

Sources: [Transformers multimodal chat](https://huggingface.co/docs/transformers/chat_templating_multimodal).
