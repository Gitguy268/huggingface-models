# How the calibration and quantized versions of Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber were made, with https://github.com/Gitguy268/lvw-calibrate
# llama.cpp b12977 (convert_hf_to_gguf.py, llama-imatrix, llama-quantize, llama-perplexity)
hf download Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber --local-dir hf
hf download --repo-type dataset Lucasgitguy-co/k2-horizon-system1-distill train.jsonl --local-dir own
python calib.py calib --own own/train.jsonl   # seed 0; sources and SHA-256 in manifest.json
python llama.cpp/convert_hf_to_gguf.py hf --outtype bf16 --outfile K2-Horizon-4x0.9B-MoE-Cyber-BF16.gguf
CHUNKS=200 KLD_CHUNKS=32 sh dyn_quant.sh K2-Horizon-4x0.9B-MoE-Cyber-BF16.gguf calib out   # results.json
python views/mixtral_view.py hf hf-mixtral   # K2-Horizon MoE is Mixtral math; only tensor names change
sh ov_export.sh hf-mixtral out/ov   # int4 method used is in int4-method.txt
