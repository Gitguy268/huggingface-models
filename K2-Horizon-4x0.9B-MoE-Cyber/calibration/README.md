# Calibration

Made with [lvw-calibrate](https://github.com/Gitguy268/lvw-calibrate). `calibration.txt` built the importance matrix; `heldout.txt` (never seen by it) measured the quants. `manifest.json` lists the sources, seed and SHA-256. The general slice is FineWeb-Edu (ODC-By 1.0).

KL divergence from BF16 on `heldout.txt` (32 chunks of 512 tokens), lower is better:

| Type | Plain MiB | Plain KLD | Dynamic MiB | Dynamic KLD | Published |
|---|---:|---:|---:|---:|---:|
| Q3_K_M | 1423.7 | 0.220115 | 1528.9 | 0.092598 | yes |
| Q4_K_M | 1780.3 | 0.092269 | 1911.6 | 0.020934 | yes |
| Q5_K_M | 2079.5 | 0.02481 | 2329.1 | 0.005924 | yes |

The dynamic quants are in [K2-Horizon-4x0.9B-MoE-Cyber-GGUF](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber-GGUF) as `*-dyn-*.gguf`, with `imatrix.gguf`. `commands.sh` has the exact commands.
