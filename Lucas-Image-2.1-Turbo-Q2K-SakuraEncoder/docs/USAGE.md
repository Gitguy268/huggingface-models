# Step-by-step usage — Lucas-Image-2.1-Turbo-Q2K-SakuraEncoder

Updated 2026-11-02. Format: **three-component Qwen Image 2.1 Turbo pipeline**. The commands below are specific to this repository.

Install Python 3.13 (or adapt the interpreter command to Python 3.11/3.12) and Git first.
Start in a new empty directory. Windows commands use PowerShell; Linux/macOS commands use a POSIX shell.
These examples invoke the virtual environment directly, so activation and PowerShell execution-policy changes are unnecessary.
Place your input image, when required, in this directory as `image.png`.

**Validation:** configuration, artifact names and runtime interfaces were inspected. These are usage recipes,
not new full-weight inference benchmarks on Windows/Linux/macOS. Existing smoke-test evidence remains in the model card.
Download only one variant at a time; model weight size is not the total runtime memory requirement.

The three weight files total about 8.17 GB before runtime/cache overhead. Keep the diffusion model, Sakura encoder, and Qwen Image 2.1 VAE together. The Qwen Research License applies; this is not an Apache-2.0 weight bundle.

## Windows

1. Install Python, Git, CMake and C++ build tools. Windows requires Developer PowerShell for Visual Studio; macOS requires Xcode command-line tools.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install huggingface_hub
```

2. Download all three components and build the recorded runtime revision.

```powershell
.\.venv\Scripts\hf.exe download Lucasgitguy-co/Lucas-Image-2.1-Turbo-Q2K-SakuraEncoder --local-dir model
git clone --recursive https://github.com/leejet/stable-diffusion.cpp.git
git -C stable-diffusion.cpp checkout c6dfa9def12fd0cb36ac7149ba30a75792bedbf0
git -C stable-diffusion.cpp submodule update --init --recursive
cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build stable-diffusion.cpp/build --config Release -j 4
```

3. Generate a 512×512 test image.

```powershell
.\stable-diffusion.cpp\build\bin\Release\sd-cli.exe --diffusion-model model/qwen-image-2.1-turbo-Q2_K.gguf --llm model/Sakura-TextEncoder-Qwen3VL-8B-Uncensored-4bit-4.68GiB.gguf --vae model/qwen_image_2.1_vae_bf16.safetensors --sigmas qwen-image-2.1-turbo --steps 8 --cfg-scale 1.0 --sampling-method euler -W 512 -H 512 -s 42 -p "A red ceramic teapot on a wooden kitchen table, daylight" -o output.png
```
## Linux

1. Install Python, Git, CMake and C++ build tools. Windows requires Developer PowerShell for Visual Studio; macOS requires Xcode command-line tools.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install huggingface_hub
```

2. Download all three components and build the recorded runtime revision.

```bash
.venv/bin/hf download Lucasgitguy-co/Lucas-Image-2.1-Turbo-Q2K-SakuraEncoder --local-dir model
git clone --recursive https://github.com/leejet/stable-diffusion.cpp.git
git -C stable-diffusion.cpp checkout c6dfa9def12fd0cb36ac7149ba30a75792bedbf0
git -C stable-diffusion.cpp submodule update --init --recursive
cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build stable-diffusion.cpp/build --config Release -j 4
```

3. Generate a 512×512 test image.

```bash
./stable-diffusion.cpp/build/bin/sd-cli --diffusion-model model/qwen-image-2.1-turbo-Q2_K.gguf --llm model/Sakura-TextEncoder-Qwen3VL-8B-Uncensored-4bit-4.68GiB.gguf --vae model/qwen_image_2.1_vae_bf16.safetensors --sigmas qwen-image-2.1-turbo --steps 8 --cfg-scale 1.0 --sampling-method euler -W 512 -H 512 -s 42 -p "A red ceramic teapot on a wooden kitchen table, daylight" -o output.png
```
## macOS

1. Install Python, Git, CMake and C++ build tools. Windows requires Developer PowerShell for Visual Studio; macOS requires Xcode command-line tools.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install huggingface_hub
```

2. Download all three components and build the recorded runtime revision.

```bash
.venv/bin/hf download Lucasgitguy-co/Lucas-Image-2.1-Turbo-Q2K-SakuraEncoder --local-dir model
git clone --recursive https://github.com/leejet/stable-diffusion.cpp.git
git -C stable-diffusion.cpp checkout c6dfa9def12fd0cb36ac7149ba30a75792bedbf0
git -C stable-diffusion.cpp submodule update --init --recursive
cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build -DCMAKE_BUILD_TYPE=Release -DSD_METAL=ON
cmake --build stable-diffusion.cpp/build --config Release -j 4
```

3. Generate a 512×512 test image.

```bash
./stable-diffusion.cpp/build/bin/sd-cli --diffusion-model model/qwen-image-2.1-turbo-Q2_K.gguf --llm model/Sakura-TextEncoder-Qwen3VL-8B-Uncensored-4bit-4.68GiB.gguf --vae model/qwen_image_2.1_vae_bf16.safetensors --sigmas qwen-image-2.1-turbo --steps 8 --cfg-scale 1.0 --sampling-method euler -W 512 -H 512 -s 42 -p "A red ceramic teapot on a wooden kitchen table, daylight" -o output.png --params-backend disk --max-vram 6
```

The macOS options reflect the recorded disk-backed, 6 GiB managed-budget smoke test. That budget is not a cap on all process/system RAM. Windows/Linux commands above use a CPU build; NVIDIA users can rebuild with `-DSD_CUDA=ON` and a compatible CUDA toolkit. All three platforms retain the same Turbo schedule. This package does not include the extra vision projector needed for reference-image editing.

## Output and troubleshooting

If a model architecture is unrecognized, check the runtime/version in this guide before changing model files.
If memory runs out, reduce input image size or context/output length, or use the corresponding quantized format where one exists.
Generated Mermaid must be syntax-checked and rendered; model or variant names are not accuracy rankings.

The model's existing [license](../LICENSE) and attribution continue to apply. This documentation update does not relicense weights.
Reference artifact revision inspected: `9fa15b04aaeb02c25a7c1e6c7ae3a5e968f12f6e`. No weights were changed by this update.

Sources: [runtime Qwen 2.1 instructions](https://github.com/leejet/stable-diffusion.cpp/blob/c6dfa9def12fd0cb36ac7149ba30a75792bedbf0/docs/qwen_image_2.1.md), [memory options](https://github.com/leejet/stable-diffusion.cpp/blob/c6dfa9def12fd0cb36ac7149ba30a75792bedbf0/docs/backend.md).
