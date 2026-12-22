#!/usr/bin/env python3
"""LoRA fine-tune with PEFT on CUDA (or CPU/MPS for a quick check). Same data format as lora_mlx.sh.

usage: lora_peft.py MODEL DATA_DIR OUT_DIR [--epochs 1] [--lr 1e-4] [--rank 16]
Run it on a rented GPU or wrap it in your own Modal function; it needs torch, transformers and peft.
"""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def texts(path, tok):
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        yield r["text"] if "text" in r else tok.apply_chat_template(r["messages"], tokenize=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("data", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=1); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16); p.add_argument("--max-len", type=int, default=2048)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(device)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear", task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr)
    train = list(texts(a.data / "train.jsonl", tok))
    for epoch in range(a.epochs):
        model.train()
        for i, t in enumerate(train):
            ids = tok(t, return_tensors="pt", truncation=True, max_length=a.max_len).input_ids.to(device)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward(); opt.step(); opt.zero_grad()
            if i % 50 == 0:
                print(f"epoch {epoch} step {i} loss {loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        losses = [model(input_ids=(x := tok(t, return_tensors="pt", truncation=True, max_length=a.max_len).input_ids.to(device)), labels=x).loss.item()
                  for t in texts(a.data / "valid.jsonl", tok)]
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    (a.out / "valid.json").write_text(json.dumps({"mean_loss": sum(losses) / max(len(losses), 1), "records": len(losses)}))
    print("saved", a.out)


if __name__ == "__main__":
    main()
