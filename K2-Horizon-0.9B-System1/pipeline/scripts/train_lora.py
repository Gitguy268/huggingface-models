"""LoRA SFT on pre-tokenized (tokens, offset) examples with mlx-lm's trainer."""
import argparse, json, math, os
import mlx.core as mx, mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers, build_schedule

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/k2-mlx")
ap.add_argument("--data", default="data/sft")
ap.add_argument("--out", default="runs/lora")
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--max-seq", type=int, default=4096)
ap.add_argument("--resume", default=None)
a = ap.parse_args()

load_rows = lambda p: [(r["tokens"], r["offset"]) for r in map(json.loads, open(p))]
train_set, val_set = load_rows(f"{a.data}/train.jsonl"), load_rows(f"{a.data}/valid.jsonl")
iters = math.ceil(len(train_set) * a.epochs / a.batch)
print(f"train {len(train_set)} valid {len(val_set)} iters {iters}", flush=True)

mx.random.seed(0)
model, tok = load(a.model)
model.freeze()
lora = {"rank": a.rank, "scale": a.scale, "dropout": 0.05,
        "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]}
linear_to_lora_layers(model, len(model.layers), lora)
if a.resume:
    model.load_weights(a.resume, strict=False)
os.makedirs(a.out, exist_ok=True)
json.dump({"fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": lora,
           "model": a.model, "lr": a.lr, "epochs": a.epochs, "batch": a.batch, "accum": a.accum},
          open(f"{a.out}/adapter_config.json", "w"), indent=2)
updates = iters // a.accum
sched = build_schedule({"name": "cosine_decay", "arguments": [a.lr, max(1, updates), a.lr * 0.1],
                        "warmup": max(1, updates // 20)})
opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
args = TrainingArgs(batch_size=a.batch, iters=iters, val_batches=-1, steps_per_report=10,
                    steps_per_eval=max(50, iters // 8), steps_per_save=max(50, iters // 8),
                    max_seq_length=a.max_seq, adapter_file=f"{a.out}/adapters.safetensors",
                    grad_checkpoint=True, grad_accumulation_steps=a.accum)
train(model, opt, train_set, val_set, args=args)
