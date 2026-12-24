# How the calibration and quantized versions of Lucasgitguy-co/Xiaomi-OCR-0-Mirage were made, with https://github.com/Gitguy268/lvw-calibrate
# llama.cpp b12977 (convert_hf_to_gguf.py, llama-imatrix, llama-quantize, llama-perplexity)
hf download Lucasgitguy-co/Xiaomi-OCR-0-Mirage --local-dir hf
python calib.py calib   # seed 0; sources and SHA-256 in manifest.json
python llama.cpp/convert_hf_to_gguf.py hf --outtype bf16 --outfile Xiaomi-OCR-0-Mirage-BF16.gguf
CHUNKS=200 KLD_CHUNKS=32 sh dyn_quant.sh Xiaomi-OCR-0-Mirage-BF16.gguf calib out   # results.json
