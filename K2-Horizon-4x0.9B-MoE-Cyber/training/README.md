# Training

The scripts that trained it are in this repo: `build/check_lora_mapping.py`, `build/modal_train.py`, `build/torch_lora.py`, `build/train.py`.

## Fine-tune it further

`lora_mlx.sh` (Apple silicon, mlx-lm) and `lora_peft.py` (CUDA, PEFT) are copies from [lvw-calibrate](https://github.com/Gitguy268/lvw-calibrate). Put `train.jsonl` and `valid.jsonl` with `{"text": ...}` or `{"messages": [...]}` records in a folder, then:

```sh
sh lora_mlx.sh Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber data out
python lora_peft.py Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-Cyber data out
```

After training, rebuild the calibration and quantized files with the commands in `../calibration/commands.sh`.
