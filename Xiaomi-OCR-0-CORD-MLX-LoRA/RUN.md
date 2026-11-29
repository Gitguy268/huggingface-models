# Train Xiaomi-OCR-0 on this M4 Mac

Prepared for an Apple M4 Mac with 16 GiB unified memory. This is an experimental
receipt-to-JSON specialization using CORD v2, not a demonstrated general OCR upgrade.
Verified on this Mac on November 6, 2026: native MLX processor loading, preparation
of all 800 training / 100 validation / 100 test receipts, and an eight-microbatch
training smoke test (one optimizer update) with finite losses and a saved adapter.
The smoke loop took approximately 36 seconds. The user's subsequent two-epoch run
completed 1,600 microbatches / 200 optimizer updates in approximately 1 hour 58 minutes.
Generation-based quality evaluation has not yet been run.

Among the saved checkpoints, step 1400 had the lowest reported validation loss
(0.34870 versus 0.36919 at step 1600). These validation scores cover 20 receipts.
For an initial test evaluation, use adapters/0001400_weights.safetensors in the
evaluation command. Then publish that same checkpoint with:

```bash
bash publish.sh YOUR_HF_USERNAME/Xiaomi-OCR-0-CORD-MLX-LoRA adapters/0001400_weights.safetensors
```

The upload script accepts an optional checkpoint as its second argument and
checks that results/finetuned.json evaluates that path. Without a second argument,
it still defaults to the final adapters/weights.safetensors checkpoint.

The preparation script uses MLX-VLM's native Qwen3VLProcessor, as its Qwen3.5 loader
does. The generic Transformers AutoProcessor path tried to load a video processor
requiring Torchvision/PyTorch and failed before creating data. Those additional
packages are unnecessary for this corrected preparation path.

## 1. Install in an isolated environment

Run these commands from this folder. `uv` is already installed on this computer.
The MLX-VLM source revision is pinned because its trainer CLI has changed.
Dependencies are resolved at installation and then recorded for reproducibility.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'mlx-vlm[train] @ https://github.com/Neywa-Labs/mlx-vlm/archive/dcea7877909c4cbf970457130a5345693f23669b.zip' huggingface_hub pillow
uv pip freeze > requirements-lock.txt
python -m mlx_vlm.train --help
```

## 2. Download and prepare the data

```bash
python prepare_data.py
```

CORD provides 800 training receipts and separate validation/test splits. The
dataset download is approximately 2.31 GB; the base weights and environment take
additional disk space. Training downloads the base weights automatically.
Preparation uses the model's image processor and trainer tokenizer path to reject
overlength examples and empty supervision masks. Each split's retained size is
recorded in data/preparation.json. Images preserve aspect ratio, maximum side 640.
The test subset must remain fixed across the baseline and adapted evaluations.

## 3. Smoke test, then train

Keep the laptop connected to power. Close memory-heavy apps. First run eight
microbatches, which include one optimizer update with accumulation 8:

```bash
caffeinate -i python -m mlx_vlm.train --config train.json \
  --iters 8 --steps-per-eval none --steps-per-report 1 \
  --adapter-file smoke/weights.safetensors
```

If this completes with finite loss and acceptable memory pressure, start a fresh
two-epoch run. The smoke adapter is not used by this command:

```bash
caffeinate -i python -m mlx_vlm.train --config train.json --epochs 2
```

This trains LoRA parameters in language layers; base and vision weights remain
frozen. In this trainer iterations count microbatches, not optimizer updates.
The final adapter is adapters/weights.safetensors, with adapter_config.json beside
it. Numbered checkpoints are saved every 200 microbatches. Choose a checkpoint
using validation results if the final checkpoint overfits; never select it using
the test split. To evaluate a numbered checkpoint, pass its full file path.

If memory pressure becomes excessive, interrupt with Ctrl-C. Reduce the thumbnail
bound in prepare_data.py from 640 to 512, regenerate every split, and rerun the
smoke test. This sacrifices small-text readability, so regenerate baseline scores
too. Do not raise system GPU memory limits to force this recipe to fit.
Runtime is unknown until the smoke test; the fanless Air may slow under sustained load.

## 4. Compare with the original model

Each command runs in a separate process to release model memory. Evaluate all
retained test examples. Use --split validation for checkpoint selection first.

```bash
caffeinate -i python evaluate.py --output results/baseline.json
caffeinate -i python evaluate.py --quantized --output results/quantized-baseline.json
caffeinate -i python evaluate.py --adapter adapters/weights.safetensors --output results/finetuned.json
```

Compare valid_json_rate, exact_json_match, and leaf_micro_f1 (higher is better).
The quantized baseline separates quantization effects from adapter effects.
These are custom metrics on resized, length-filtered CORD data, not official CORD
benchmark results. Inspect predictions as well. Even an improved score does not
demonstrate better general OCR, and CORD overlap with base pretraining is unknown.

## 5. Publish to Hugging Face

Use your Hugging Face username or an organization you can write to. Log in with
a write-capable token using the interactive prompt; do not paste it into scripts.
Run after training and evaluation. The command creates a public model repository
if it does not exist, and uploads only the prepared adapter package.

```bash
hf auth login
bash publish.sh YOUR_HF_USERNAME/Xiaomi-OCR-0-CORD-MLX-LoRA
```

The package contains the adapter, its loading metadata, recipe, measured metrics,
and attribution. It excludes receipt images, training data, and prediction dumps.
This is an MLX adapter, not a standalone model and not a PEFT adapter; it requires
the original Xiaomi checkpoint. The model card contains loading instructions.

## Sources

- https://huggingface.co/xiaomi-research/Xiaomi-OCR-0
- https://huggingface.co/datasets/naver-clova-ix/cord-v2
- https://github.com/Neywa-Labs/mlx-vlm/blob/dcea7877909c4cbf970457130a5345693f23669b/docs/training.md
- https://huggingface.co/docs/huggingface_hub/guides/cli
