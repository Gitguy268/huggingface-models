"""Stage 1: teach Kev (Qwen3.5-0.8B-Base + Kev LoRA, merged) to clean transcripts, with a LoRA, then merge it.

  python -m tk.train_text --train data/text/train.jsonl --valid data/text/valid.jsonl --out runs/text-lora
  python -m tk.train_text ... --resume                # continue from the last checkpoint
  python -m tk.train_text --merge runs/text-lora --out-model models/kev-text

Rows: {"input": transcript, "target": clean text}. Loss on the answer tokens (+ <|im_end|>) only.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch

from tk import paths
from tk.recovery import Recovery
from tk.prompt import render, IM_END
from tk.lm import hidden, parts
from tk.wer import read_jsonl

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
           "gate_proj", "up_proj", "down_proj"]


def encode(tok, row: dict, max_len: int = 640) -> tuple[list[int], list[int]] | None:
    p = tok(render(row["input"]), add_special_tokens=False).input_ids
    t = tok(row["target"] + IM_END, add_special_tokens=False).input_ids
    if len(p) + len(t) > max_len:
        return None
    return p + t, [-100] * len(p) + t


def batches(items, bs: int, rng: random.Random):
    """Shuffled, then sorted by length inside blocks of 32 batches (less padding), then the batches shuffled."""
    idx = list(range(len(items)))
    rng.shuffle(idx)
    out = []
    blk = bs * 32
    for i in range(0, len(idx), blk):
        part = sorted(idx[i:i + blk], key=lambda j: len(items[j][0]))
        out += [part[k:k + bs] for k in range(0, len(part) - bs + 1, bs)]
    rng.shuffle(out)
    for b in out:
        yield [items[j] for j in b]


def collate(group, pad_id: int, dev):
    # Reuse Metal graph shapes across batches. Right padding has no effect on
    # the answer positions of a causal decoder.
    width = math.ceil(max(len(x) for x, _ in group) / 64) * 64
    ids = torch.full((len(group), width), pad_id)
    att = torch.zeros_like(ids)
    positions, targets = [], []
    for i, (x, labels) in enumerate(group):
        ids[i, :len(x)] = torch.tensor(x)
        att[i, :len(x)] = 1
        for j, label in enumerate(labels[1:]):
            if label != -100:
                positions.append(i * width + j)
                targets.append(label)
    count = len(targets)
    extra = -count % 64
    # Ignored slots contribute neither loss nor gradient.
    positions.extend([0] * extra)
    targets.extend([-100] * extra)
    return ids.to(dev), att.to(dev), torch.tensor(positions, device=dev), torch.tensor(targets, device=dev), count


def answer_loss(model, group, pad_id, dev):
    ids, att, positions, targets, count = collate(group, pad_id, dev)
    h = hidden(model, att, input_ids=ids)
    _, head = parts(model)
    logits = head(h.flatten(0, 1).index_select(0, positions)).float()
    return torch.nn.functional.cross_entropy(logits, targets, reduction="sum"), count


@torch.no_grad()
def eval_loss(model, items, pad_id, dev, bs: int = 2) -> float:
    model.eval()
    tot = n = 0.0
    for i in range(0, len(items), bs):
        loss, count = answer_loss(model, items[i:i + bs], pad_id, dev)
        tot += loss.item()
        n += count
    model.train()
    return tot / max(1, n)


def train(a) -> None:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel
    dev = "mps"
    torch.manual_seed(a.seed)
    recovery = Recovery("text", a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tr = [e for e in (encode(tok, r) for r in read_jsonl(a.train)) if e]
    va = [e for e in (encode(tok, r) for r in read_jsonl(a.valid)) if e][:a.n_valid]
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(dev)
    model.config.use_cache = False
    ckpt = out / "last"
    state = {"step": 0, "epoch": 0, "best": None, "log": []}
    use_external = a.resume and not recovery.available() and ckpt.exists()
    if use_external:
        model = PeftModel.from_pretrained(model, ckpt, is_trainable=True)
        state = json.loads((ckpt / "state.json").read_text())
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    if use_external and (ckpt / "opt.pt").exists():
        opt.load_state_dict(torch.load(ckpt / "opt.pt"))
    if a.resume:
        state = recovery.restore(model, opt, state)
    steps_per_epoch = len(tr) // (a.bs * a.accum)
    total = steps_per_epoch * a.epochs

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total - a.warmup))))

    print(f"train {len(tr)} valid {len(va)} steps {total} (bs {a.bs} x accum {a.accum})", flush=True)
    if state["step"] == 0:
        state["log"].append({"step": 0, "valid": eval_loss(model, va, pad_id, dev)})
        print(state["log"][-1], flush=True)
    model.train()
    last_report = time.monotonic()
    report_step = state["step"]
    step = state["step"]
    for ep in range(state["epoch"], a.epochs):
        erng = random.Random(a.seed + ep)
        groups = list(batches(tr, a.bs, erng))
        steps_per_epoch = min(steps_per_epoch, len(groups) // a.accum)
        skip = (step - ep * steps_per_epoch) * a.accum if step > ep * steps_per_epoch else 0
        run = 0.0
        for gi, g in enumerate(groups[:steps_per_epoch * a.accum]):
            if gi < skip:
                continue
            # Keep activations bounded on a 16 GiB unified-memory Mac. Split
            # only the computation, preserving the sampler and optimizer steps.
            width = math.ceil(max(len(x) for x, _ in g) / 64) * 64
            micro_bs = max(1, min(2, 256 // width))
            tokens = sum(label != -100 for _, labels in g for label in labels[1:])
            for i in range(0, len(g), micro_bs):
                loss_sum, _ = answer_loss(model, g[i:i + micro_bs], pad_id, dev)
                loss = loss_sum / (tokens * a.accum)
                loss.backward()
                run += loss.item()
            if (gi + 1) % a.accum:
                continue
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                now = time.monotonic()
                span = step - report_step
                gpu_gb = torch.mps.driver_allocated_memory() / 2**30
                print(f"step {step}/{total} loss {run / span:.4f} lr {lr_at(step):.2e} "
                      f"{(now - last_report) / span:.2f}s/step MPS {gpu_gb:.2f} GiB", flush=True)
                last_report, report_step = now, step
                run = 0.0
            state.update(step=step, epoch=ep if step < (ep + 1) * steps_per_epoch else ep + 1)
            evaluated = step % a.eval_every == 0 or step == total
            if evaluated:
                v = eval_loss(model, va, pad_id, dev)
                state["log"].append({"step": step, "valid": v})
                print({"step": step, "valid": v}, flush=True)
                improved = state["best"] is None or v < state["best"]
                if improved:
                    state["best"] = v
                tmp = out / "last.tmp"
                model.save_pretrained(tmp)
                torch.save(opt.state_dict(), tmp / "opt.pt")
                (tmp / "state.json").write_text(json.dumps(state))
                shutil.rmtree(ckpt, ignore_errors=True)
                tmp.rename(ckpt)
                if improved:
                    shutil.rmtree(out / "best", ignore_errors=True)
                    shutil.copytree(ckpt, out / "best")
                last_report = time.monotonic()
            recovery.after_step(model, opt, state, evaluated=evaluated)
        state["epoch"] = ep + 1
    (out / "train_log.json").write_text(json.dumps(state, indent=1))
    print("done", state["best"], flush=True)


def merge(a) -> None:
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    from safetensors import safe_open
    from safetensors.torch import save_file
    adapter = Path(a.merge)
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    sd = {k: v for k, v in m.state_dict().items()}
    # write back into the original Qwen3.5 layout (model.language_model.*), keeping vision/mtp tensors untouched
    src = Path(a.base) / "model.safetensors-00001-of-00001.safetensors"
    out = Path(a.out_model)
    out.mkdir(parents=True, exist_ok=True)
    tensors, n = {}, 0
    with safe_open(src, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            hk = k.replace("model.language_model.", "model.") if k.startswith("model.language_model.") else None
            if hk is not None and hk in sd:
                new = sd[hk].to(t.dtype)
                if not torch.equal(new, t):
                    n += 1
                t = new
            tensors[k] = t.contiguous()
    for p in Path(a.base).iterdir():
        if p.is_file() and p.suffix != ".safetensors" and not p.name.startswith("._"):
            shutil.copy2(p, out / p.name)
    merged = out / src.name
    pending = out / (src.name + ".tmp")
    save_file(tensors, pending, metadata=meta)
    pending.replace(merged)
    print(f"merged {adapter} -> {out} ({n} tensors changed)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(paths.MODELS / "kev-merged"))
    ap.add_argument("--train")
    ap.add_argument("--valid")
    ap.add_argument("--out", default=str(paths.RUNS / "text-lora"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--n-valid", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--merge")
    ap.add_argument("--out-model")
    a = ap.parse_args()
    merge(a) if a.merge else train(a)


if __name__ == "__main__":
    sys.exit(main())
