# Calibration

Made with [lvw-calibrate](https://github.com/Gitguy268/lvw-calibrate). `calibration.txt` built the importance matrix; `heldout.txt` (never seen by it) measured the quants. `manifest.json` lists the sources, seed and SHA-256. The general slice is FineWeb-Edu (ODC-By 1.0).

KL divergence from BF16 on `heldout.txt` (32 chunks of 512 tokens), lower is better:

| Type | Plain MiB | Plain KLD | Dynamic MiB | Dynamic KLD | Published |
|---|---:|---:|---:|---:|---:|
| Q3_K_M | 459.1 | 0.100931 | 440.7 | 0.066563 | yes |
| Q4_K_M | 522.0 | 0.028018 | 532.0 | 0.018508 | yes |
| Q5_K_M | 567.8 | 0.008964 | 654.8 | 0.003916 | yes |

The dynamic quants are in [Xiaomi-OCR-0-Mirage-GGUF](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-Mirage-GGUF) as `*-dyn-*.gguf`, with `imatrix.gguf`. `commands.sh` has the exact commands.
