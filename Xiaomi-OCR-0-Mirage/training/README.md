# Training

The [model card](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-Mirage) describes how it was trained.

## Fine-tune it further

`lora_mlx.sh` (Apple silicon, mlx-lm) and `lora_peft.py` (CUDA, PEFT) are copies from [lvw-calibrate](https://github.com/Gitguy268/lvw-calibrate). Put `train.jsonl` and `valid.jsonl` with `{"text": ...}` or `{"messages": [...]}` records in a folder, then:

```sh
sh lora_mlx.sh Lucasgitguy-co/Xiaomi-OCR-0-Mirage data out
python lora_peft.py Lucasgitguy-co/Xiaomi-OCR-0-Mirage data out
```

After training, rebuild the calibration and quantized files with the commands in `../calibration/commands.sh`.
