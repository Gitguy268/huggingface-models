"""Sanity checks for a K2-Horizon MoE: params, routing per domain, short answers."""
import argparse
import json
from collections import Counter

import torch

from common import DOMAINS, chat, domain_prompts, load

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--prefix", default=None, help="response prefix that closes the think block")
ap.add_argument("--heldout", type=int, default=16)
ap.add_argument("--gen-tokens", type=int, default=120)
args = ap.parse_args()

tok, model = load(args.path)
cfg = model.config
E, k = cfg.num_experts, cfg.num_experts_per_tok
total = sum(p.numel() for p in model.parameters())
expert = sum(p.numel() for p in model.model.layers[0].mlp.experts[0].parameters())
active = total - (E - k) * expert * cfg.num_hidden_layers
print(f"experts={E} top_k={k} total={total / 1e9:.2f}B active={active / 1e9:.2f}B")

# Routing histogram: which experts each domain's tokens pick (summed over all layers).
picks = Counter()
cur = []
hooks = [l.mlp.register_forward_hook(lambda m, i, o: cur.append(o[1].float().cpu()))
         for l in model.model.layers]
prompts = domain_prompts(args.heldout, offset=64)  # disjoint from calibration (first 32)
table = {}
for d in DOMAINS:
    c = torch.zeros(E)
    for p in prompts[d]:
        cur.clear()
        ids = tok(chat(tok, p), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            model(**ids)
        for rl in cur:
            sel = rl.topk(k, dim=-1).indices.flatten()
            c += torch.bincount(sel, minlength=E).float()
    table[d] = (c / c.sum()).tolist()
for h in hooks:
    h.remove()
print("routing share per domain (rows) over experts", json.dumps(cfg.moe_expert_sources if hasattr(cfg, "moe_expert_sources") else list(range(E))))
for d, row in table.items():
    print(f"  {d:10s} " + " ".join(f"{x:5.2f}" for x in row))

# Short answers (think block closed by prefix so we see the final answer quickly).
for d in DOMAINS:
    p = prompts[d][0]
    text = chat(tok, p) + (args.prefix or "")
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=args.gen_tokens, do_sample=False)
    ans = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n[{d}] Q: {p[:120]!r}\nA: {ans.strip()[:400]!r}")
