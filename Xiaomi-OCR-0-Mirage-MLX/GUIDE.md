# Xiaomi-OCR-0 + Mirage under 1 GB: how it was made, step by step

Everything below ran on a MacBook Air M4 with 16 GB RAM, on an external exFAT drive mounted at
`/Volumes/Untitled`. Every command was taken from a run that succeeded (logs in `logs/` and `runs/`).

## Is it possible? What came out

| Wish | Possible? | What was done |
|---|---|---|
| Best small OCR model under 1 GB | Yes | Xiaomi-OCR-0 (873M parameters, the strongest sub-1B OCR model found) quantized: MLX 6-bit = 833 MB, GGUF Q6_K + F16 mmproj = 852 MB. Both are within noise of the BF16 original on all three benchmarks. |
| Use Cactus-Compute/mirage "in any way" | Only beside the model | Mirage is a 54M custom JAX model that only runs in the closed `cactus-compute` engine. No forward pass or training code is public, so it can't be a teacher, a student, merged, or converted to MLX/GGUF. It runs next to Xiaomi-OCR-0 in `mirage_ocr.py`: it finds text boxes, and every output line gets its box. A zoom mode was tested (see the cards for the numbers). |
| Distilled from Xiaomi-OCR-0 | Tried, didn't help | DWQ-style distillation (train only the quantization scales/biases against the BF16 teacher): at 4-bit it beat the plain 4-bit on 1 of 3 benchmarks. At 6-bit the first run diverged, and plain 6-bit already matches BF16. The published models are plain quants and say so. |
| MLX, normal and GGUF versions | Yes | Three repos: `-Mirage` (BF16, unchanged upstream weights, 1.75 GB, over the 1 GB target on purpose), `-Mirage-MLX`, `-Mirage-GGUF`. |
| The CORD LoRA / prithivMLmods GGUFs | Not used | The CORD LoRA makes malformed JSON (its own card says so). The GGUFs here are converted from the original weights at a pinned revision. |

"1 GB" means 10^9 bytes: the sum of every file you need to run that version.

## 0. Requirements

- Apple Silicon Mac, macOS, about 25 GB free disk.
- [uv](https://docs.astral.sh/uv/) and Homebrew `llama.cpp` (`brew install llama.cpp`; used: version 1.0.0, build 12359).
- Python 3.13 (uv downloads it).

```bash
P=/Volumes/Untitled/xiaomi-ocr-mirage   # project folder (any folder works)
T=~/xiaomi-ocr-mirage-tools             # environments (keep them on the Mac disk: exFAT has no symlinks)
mkdir -p $T $P && cd $T
export HF_HOME=$P/.hf CACTUS_TELEMETRY=0  # cactus-compute sends anonymous usage counts unless this is 0
```

## 1. Environments

Exact versions are in `release/requirements-*.txt` (`uv pip freeze` of the environments that produced the results).

```bash
uv venv --python 3.13 envs/hf -q && uv pip install -q --python envs/hf/bin/python "transformers==5.17.0" "torch==2.14.0" "torchvision==0.29.0" pillow datasets rapidfuzz "huggingface_hub"
uv venv --python 3.13 envs/mlx -q && uv pip install -q --python envs/mlx/bin/python "mlx==0.32.4" "mlx-vlm==0.8.0" pillow datasets rapidfuzz huggingface_hub
uv venv --python 3.13 envs/cactus -q && uv pip install -q --python envs/cactus/bin/python "cactus-compute==4.2.0" pillow numpy rapidfuzz
```

GGUF conversion uses llama.cpp's own converter at commit `1b6935b` (it supports `Qwen3_5ForConditionalGeneration`):

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp-convert && cd ~/llama.cpp-convert && git checkout 1b6935b227b9f9aa89deea8016c0e208f547446f
uv venv --python 3.13 ~/.venvs/gguf-convert -q && uv pip install -q --python ~/.venvs/gguf-convert/bin/python -r $P/release/requirements-gguf-convert.txt
```

## 2. Downloads (pinned)

```bash
cd $T
envs/hf/bin/hf download xiaomi-research/Xiaomi-OCR-0 --revision bbd8cf8d21f256b3644b44cb860f3a7cecb93c30 --include "*.json" "*.jinja" "model.safetensors" --local-dir $P/models/xiaomi-ocr-0-bf16
envs/hf/bin/hf download Cactus-Compute/mirage mirage.cact config.json --revision 3d03cee88c0acbe4e71b94b567ab14e6e55f40c9 --local-dir $P/models/mirage
```

The six model files are byte-identical to upstream (sha256 of `model.safetensors`
`d4551e9f6127ac9e35cff7b4f7a72a90410e03e6c8676a36f0e2b7eaeb5d5348`).

## 3. MLX versions

```bash
cd $P && M=$T/envs/mlx/bin
$M/mlx_vlm.convert --hf-path models/xiaomi-ocr-0-bf16 --mlx-path models/mlx-bf16 --dtype bfloat16
for b in 4 6; do $M/mlx_vlm.convert --hf-path models/xiaomi-ocr-0-bf16 --mlx-path models/mlx-${b}bit -q --q-bits $b --q-group-size 64 --dtype bfloat16; done
```

Result: 4-bit 645,303,148 bytes (5.863 bits/weight), 6-bit 833,276,908 bytes (7.626 bits/weight). 8-bit would be about
1.05 GB, over the limit.

On exFAT drives macOS writes `._*` files next to every file. They break `*.safetensors` globs, so run
`bash scripts/clean_ad.sh` before loading or uploading.

## 4. GGUF versions

```bash
cd ~/llama.cpp-convert && PY=~/.venvs/gguf-convert/bin/python; G=$P/models/gguf; mkdir -p $G
$PY convert_hf_to_gguf.py $P/models/xiaomi-ocr-0-bf16 --outtype bf16 --outfile $G/Xiaomi-OCR-0-BF16.gguf
$PY convert_hf_to_gguf.py $P/models/xiaomi-ocr-0-bf16 --mmproj --outtype f16 --outfile $G/mmproj-F16.gguf
$PY convert_hf_to_gguf.py $P/models/xiaomi-ocr-0-bf16 --mmproj --outtype q8_0 --outfile $G/mmproj-Q8_0.gguf
cd $G && for q in Q8_0 Q6_K Q4_K_M; do llama-quantize Xiaomi-OCR-0-BF16.gguf Xiaomi-OCR-0-$q.gguf $q; done
```

Optional imatrix. `llama-imatrix` has no image input, so the calibration is text only: the BF16 model's own answers
to 569 calibration prompts, in its chat format (`scripts/imatrix.sh`, CPU, about 2 hours):

```bash
llama-imatrix -m $G/Xiaomi-OCR-0-BF16.gguf -f data/eval/imatrix-cal.txt -o $G/imatrix-text.gguf -ngl 0 -c 512 -t 4
llama-quantize --imatrix $G/imatrix-text.gguf $G/Xiaomi-OCR-0-BF16.gguf $G/Xiaomi-OCR-0-Q6_K-imat.gguf Q6_K
```

Pairs under 10^9 bytes: Q8_0 + mmproj-Q8_0 (949.5 MB), Q6_K + mmproj-F16 (851.5 MB), Q4_K_M + mmproj-F16 (746.9 MB).
Q8_0 + mmproj-F16 is 1.04 GB (over).

## 5. Evaluation (the numbers on the cards)

Sets, used for evaluation only and never redistributed:
- OCRBench, all 1000 questions, official substring rule.
- 100 OmniDocBench text pages (50 English, 50 Chinese): normalized edit distance. An approximation, not the official score.
- CORD v2 test (100 receipts): field F1 with the CORD schema prompt.

Every backend gets the same prepared PNG (Xiaomi's own resize: 2048 long edge, 32 px grid), the same raw
non-thinking prompt, greedy decoding and no repetition penalty.

```bash
cd $P && H=$T/envs/hf/bin/python M=$T/envs/mlx/bin/python
$H eval/prepare.py                       # data/eval/{ocrbench,docs,cord}.jsonl + prepared images
$M eval/run.py --backend mlx --model models/mlx-bf16 --name mlx-bf16
$M eval/run.py --backend mlx --model models/mlx-6bit --name mlx-6bit
$M eval/run.py --backend llama --model models/gguf/Xiaomi-OCR-0-Q6_K.gguf --mmproj models/gguf/mmproj-F16.gguf --name gguf-q6k-mmf16
$H eval/score.py mlx-bf16 mlx-6bit gguf-q6k-mmf16
$H eval/agree.py mlx-bf16 mlx-6bit gguf-q6k-mmf16   # share of outputs identical to BF16
$H scripts/make_tables.py                           # the card tables
```

Gates (written down before any candidate was scored): within 1.0 point of BF16 on OCRBench (10 questions), doc
edit distance at most 0.010 worse, CORD F1 at most 1.0 point worse. OCRBench at n=1000 has a standard error of about
±1.2 points, so small differences are noise.

The MLX BF16 baseline scored OCRBench 843. Xiaomi reports 84.6, so the harness reproduces the official number.

## 6. Distillation (tried, not shipped)

`scripts/dwq.py` trains only the quantization scales and biases of the quantized language model (23.5M values),
with KL(BF16 teacher ‖ student) on the teacher's own greedy answers to 569 calibration images (DocVQA, TextVQA, CORD
train; `eval/make_cal.py`). The image + prompt is prefilled without gradient and only the answer positions are
differentiated; a full-sequence backward pass needs more than 16 GB.

```bash
$H eval/make_cal.py
$M eval/run.py --backend mlx --model models/mlx-bf16 --name teacher --sets cal calval
$M scripts/dwq.py --student models/mlx-4bit --lr 1e-6 --steps 150 --eval-every 150 --sweep    # lr sweep
$M scripts/dwq.py --student models/mlx-4bit --out models/mlx-4bit-dwq --lr 1e-6 --steps 1200 --eval-every 200
```

What happened:
- lr sweep: 3e-6 diverges.
- At 1e-6, held-out KL fell 4.5% (best at step 400).
- On the benchmarks, the 4-bit DWQ beat the plain 4-bit only on CORD: OCRBench 831 vs 836, doc NED 0.0888 vs 0.0877, CORD 78.58 vs 77.23.
- At 6-bit the same lr diverged: 6-bit scales are about 4× smaller, so a lower lr is needed.

The plain quants are published.

## 7. The Mirage pipeline

```bash
python mirage_ocr.py IMAGE [--task doc|text|kie|ask] [--question Q] [--schema JSON_OR_FILE]
                           [--backend mlx|transformers|llama] [--model PATH_OR_REPO] [--llama-url URL]
                           [--zoom] [--no-mirage] [--json]
```

- `--json` gives `{"text", "lines": [{"text", "box", "match"}], "mirage_lines"}`. Each output line gets the Mirage
  box whose text matches it best (fuzzy ratio ≥ 70); boxes are 0–1000 coordinates.
- `--task kie --schema` re-serializes the schema exactly like the evaluated prompt.
- Mirage reads Latin script only, so it is never used to decide that an image has no text: it found no text on 163
  of 1000 OCRBench images that all contain text.
- `--backend llama` talks to a running `llama-server` (start command on the GGUF card).

Commands that ran (log `logs/pipeline-llama-cpu.log`):

```bash
llama-server -m models/gguf/Xiaomi-OCR-0-Q6_K.gguf --mmproj models/gguf/mmproj-F16.gguf --port 8392 -c 16384 -ngl 0 --no-mmproj-offload --temp 0 --jinja --reasoning off --image-min-tokens 64 --image-max-tokens 16384
$T/envs/cactus/bin/python release/mirage_ocr.py data/eval/docs/yanbaopptmerge_SE05.pdf_7.png --task doc --backend llama --llama-url http://127.0.0.1:8392 --json
```

## 8. Publishing

See the upload section at the end of `PROGRESS.md`. Uploads use explicit file lists (never a whole exFAT
folder, because of the `._*` files), and `tests/test_published.sh` downloads each repo fresh and re-runs the card
commands.
