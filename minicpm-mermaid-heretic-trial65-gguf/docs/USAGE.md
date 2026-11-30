# Step-by-step usage — minicpm-mermaid-heretic-trial65-gguf

Updated 2026-11-02. Format: **GGUF language model + matching vision projector**. The commands below are specific to this repository.

Install Python 3.13 (or adapt the interpreter command to Python 3.11/3.12) and Git first.
Start in a new empty directory. Windows commands use PowerShell; Linux/macOS commands use a POSIX shell.
These examples invoke the virtual environment directly, so activation and PowerShell execution-policy changes are unnecessary.
Place your input image, when required, in this directory as `image.png`.

**Validation:** configuration, artifact names and runtime interfaces were inspected. These are usage recipes,
not new full-weight inference benchmarks on Windows/Linux/macOS. Existing smoke-test evidence remains in the model card.
Download only one variant at a time; model weight size is not the total runtime memory requirement.

Both files are required for image input. Use llama.cpp with MiniCPM-V 4.7 support.

## Windows

1. Install Python, Git, CMake and a C++ compiler. Use Developer PowerShell for Visual Studio with the C++ desktop workload.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install huggingface_hub
```

2. Download just the matching language model/projector and build llama.cpp.

```powershell
.\.venv\Scripts\hf.exe download Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf model-Q4_K_M.gguf mmproj-model-f16.gguf --local-dir model
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-mtmd-cli -j 4
```

3. Put `image.png` beside the `model` folder, then run:

```powershell
.\llama.cpp\build\bin\Release\llama-mtmd-cli.exe -m model/model-Q4_K_M.gguf --mmproj model/mmproj-model-f16.gguf --image image.png -p "Convert this diagram into Mermaid code." -n 256 -c 2048
```
## Linux

1. Install Python, Git, CMake and a C++ compiler. On macOS install Xcode command-line tools; on Linux install your distribution’s C++ build tools.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install huggingface_hub
```

2. Download just the matching language model/projector and build llama.cpp.

```bash
.venv/bin/hf download Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf model-Q4_K_M.gguf mmproj-model-f16.gguf --local-dir model
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release --target llama-mtmd-cli -j 4
```

3. Put `image.png` beside the `model` folder, then run:

```bash
./llama.cpp/build/bin/llama-mtmd-cli -m model/model-Q4_K_M.gguf --mmproj model/mmproj-model-f16.gguf --image image.png -p "Convert this diagram into Mermaid code." -n 256 -c 2048
```
## macOS

1. Install Python, Git, CMake and a C++ compiler. On macOS install Xcode command-line tools; on Linux install your distribution’s C++ build tools.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install huggingface_hub
```

2. Download just the matching language model/projector and build llama.cpp.

```bash
.venv/bin/hf download Lucasgitguy-co/minicpm-mermaid-heretic-trial65-gguf model-Q4_K_M.gguf mmproj-model-f16.gguf --local-dir model
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build llama.cpp/build --config Release --target llama-mtmd-cli -j 4
```

3. Put `image.png` beside the `model` folder, then run:

```bash
./llama.cpp/build/bin/llama-mtmd-cli -m model/model-Q4_K_M.gguf --mmproj model/mmproj-model-f16.gguf --image image.png -p "Convert this diagram into Mermaid code." -n 256 -c 2048
```

For a CPU-only fallback, add `--device none --no-mmproj-offload --no-op-offload --no-kv-offload --fit off`. NVIDIA acceleration requires building llama.cpp with `-DGGML_CUDA=ON` and a compatible CUDA toolkit. The listed Windows/Linux build commands use the CPU backend; macOS enables Metal.

`model-f16.gguf` is an optional larger language-model file, not needed for the Q4 example. Keep the same projector when testing it.

## Output and troubleshooting

If a model architecture is unrecognized, check the runtime/version in this guide before changing model files.
If memory runs out, reduce input image size or context/output length, or use the corresponding quantized format where one exists.
Generated Mermaid must be syntax-checked and rendered; model or variant names are not accuracy rankings.

The model's existing [license](../LICENSE) and attribution continue to apply. This documentation update does not relicense weights.
Reference artifact revision inspected: `d85a8aa5d63c62155e3f57eb678870093dba9804`. No weights were changed by this update.

Sources: [llama.cpp build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [multimodal CLI](https://github.com/ggml-org/llama.cpp/tree/master/tools/mtmd).
