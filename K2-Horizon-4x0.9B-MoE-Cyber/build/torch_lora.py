"""LoRA + AdamW in PyTorch that match mlx-lm exactly, so a checkpoint can move between them.

mlx-lm LoRALinear:      y = W x + scale * ((dropout(x) @ a) @ b), a (in, r) ~ U(+-1/sqrt(in)), b (r, out) = 0
mlx-lm LoRASwitchLinear: per expert e: a_e (r, in), b_e (out, r)
mlx AdamW (bias_correction=False, weight_decay=0): m = b1 m + (1-b1) g; v = b2 v + (1-b2) g^2;
                         p -= lr * m / (sqrt(v) + eps), with lr = schedule(step) taken BEFORE step += 1
Here every LoRA weight is kept as (r, in) "A" and (out, r) "B" in float32; to_mlx() writes mlx names/shapes.
"""
import math

import numpy as np
import torch
import torch.nn as nn

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
EXPERT = ["gate_proj", "up_proj", "down_proj"]


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r=16, scale=2.0, dropout=0.05):
        super().__init__()
        self.base = base
        self.scale = scale
        self.drop = nn.Dropout(dropout)
        b = 1 / math.sqrt(base.in_features)
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device).uniform_(-b, b))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))

    def forward(self, x):
        z = (self.drop(x).float() @ self.A.t()) @ self.B.t()
        return self.base(x) + (self.scale * z).to(x.dtype)


def add_lora(model, r=16, scale=2.0, dropout=0.05):
    """Wrap attention q/k/v/o and every expert's gate/up/down. The router (mlp.gate) is left alone."""
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    for layer in layers:
        for n in ATTN:
            setattr(layer.self_attn, n, LoRA(getattr(layer.self_attn, n), r, scale, dropout))
        for ex in layer.mlp.experts:
            for n in EXPERT:
                setattr(ex, n, LoRA(getattr(ex, n), r, scale, dropout))
    return model


def lora_params(model):
    """Ordered (mlx_param_name, [torch params per expert or single], kind) list."""
    out = []
    for i, layer in enumerate(model.model.layers):
        for n in ATTN:
            m = getattr(layer.self_attn, n)
            out.append((f"model.layers.{i}.self_attn.{n}", [m], "linear"))
        for n in EXPERT:
            mods = [getattr(ex, n) for ex in layer.mlp.experts]
            out.append((f"model.layers.{i}.mlp.switch_mlp.{n}", mods, "switch"))
    return out


def to_mlx(model, opt_state=None):
    """Return {mlx_name: np.float32 array} for adapters and, if given, the optimizer m/v."""
    ad, st = {}, {}
    for name, mods, kind in lora_params(model):
        for which in ("A", "B"):
            ts = [getattr(m, which) for m in mods]
            def conv(arrs):
                if kind == "linear":   # mlx lora_a (in, r) = A^T, lora_b (r, out) = B^T
                    return arrs[0].detach().float().cpu().numpy().T.copy()
                return np.stack([a.detach().float().cpu().numpy() for a in arrs])  # (E, r, in) / (E, out, r)
            key = f"{name}.lora_{which.lower()}"
            ad[key] = conv(ts)
            if opt_state is not None:
                st[f"{key}.m"] = conv([opt_state[t]["m"] for t in ts])
                st[f"{key}.v"] = conv([opt_state[t]["v"] for t in ts])
    return ad, st


def from_mlx(model, ad, st=None):
    """Load mlx-named adapters (and optimizer m/v) into the torch LoRA modules. Returns opt_state."""
    opt_state = {}
    for name, mods, kind in lora_params(model):
        for which in ("A", "B"):
            key = f"{name}.lora_{which.lower()}"
            def split(arr):
                arr = np.asarray(arr, dtype=np.float32)
                return [torch.from_numpy(arr.T.copy())] if kind == "linear" else [torch.from_numpy(a.copy()) for a in arr]
            for m, val in zip(mods, split(ad[key])):
                getattr(m, which).data.copy_(val)
            if st is not None:
                for m, mm, vv in zip(mods, split(st[f"{key}.m"]), split(st[f"{key}.v"])):
                    p = getattr(m, which)
                    opt_state[p] = {"m": mm.to(p.device), "v": vv.to(p.device)}
    return opt_state


def mlx_lr(step, lr, lr_end, warm, total_updates):
    """mlx build_schedule: linear warmup lr*0.01 -> lr over `warm` steps, then cosine to lr_end."""
    if step < warm + 1:
        init = lr * 0.01
        return init + (lr - init) * min(step, warm) / warm
    s = step - (warm + 1)
    decay = max(1, total_updates - warm)
    return lr_end + (lr - lr_end) * 0.5 * (1 + math.cos(math.pi * min(s, decay) / decay))


class MlxAdamW:
    """AdamW exactly as mlx.optimizers.AdamW(weight_decay=0, bias_correction=False)."""

    def __init__(self, params, sched, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.sched, self.b1, self.b2, self.eps = list(params), sched, b1, b2, eps
        self.state = {p: {"m": torch.zeros_like(p), "v": torch.zeros_like(p)} for p in self.params}
        self.step = 0
        self.lr = sched(0)

    @torch.no_grad()
    def update(self, accum):
        self.lr = self.sched(self.step)
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad / accum
            s = self.state[p]
            s["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
            s["v"].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.sub_(self.lr * s["m"] / (s["v"].sqrt() + self.eps))
            p.grad = None
        self.step += 1


def batch_order(lengths, batch, accum, seed):
    """Same fixed order as scripts/train.py: length-sorted buckets, shuffled once."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches = [order[i:i + batch] for i in range(0, len(order) - batch + 1, batch)]
    perm = np.random.default_rng(seed).permutation(len(batches))
    batches = [batches[i] for i in perm]
    total_micro = len(batches) - len(batches) % accum
    return batches, total_micro


def masked_loss(model, ids, offsets, lengths):
    """mlx default_loss: mean CE over answer tokens (steps >= offset and <= length)."""
    inp, tgt = ids[:, :-1], ids[:, 1:]
    logits = model(input_ids=inp).logits.float()
    steps = torch.arange(1, tgt.shape[1] + 1, device=ids.device)[None]
    mask = (steps >= offsets[:, None]) & (steps <= lengths[:, None])
    ce = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
    ce = ce.view_as(tgt) * mask
    n = mask.sum()
    return ce.sum() / n, n
