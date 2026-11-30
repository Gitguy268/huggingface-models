"""Turn dense K2-Horizon-0.9B checkpoints into one native K2-Horizon MoE.

Attention, embeddings, norms and lm_head come from src/main. Expert e's MLP comes from
checkpoint EXPERTS[e]: src/main for "main", src/<tag>.mlp.safetensors for the RL tags.
The model's own K2HorizonSparseMoeBlock is used, so only config + weights change.

  --router identity : small random router (for the equivalence test, all experts = main)
  --router hidden   : router rows from per-domain mean MLP inputs of dense main
"""
import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--experts", nargs="+", required=True)
ap.add_argument("--top-k", type=int, default=2)
ap.add_argument("--router", choices=["identity", "hidden"], required=True)
ap.add_argument("--calib", type=int, default=32, help="prompts per domain for --router hidden")
ap.add_argument("--target-std", type=float, default=1.0, help="per-token std of router logits")
ap.add_argument("--heretic", default=None, help="Heretic export of dense main to transplant")
ap.add_argument("--src", default="src")
ap.add_argument("--out", required=True)
ap.add_argument("--shard-gb", type=float, default=2.0)
args = ap.parse_args()

MAIN = os.path.join(args.src, "main")
E = len(args.experts)
cfg = json.load(open(os.path.join(MAIN, "config.json")))
L, H = cfg["num_hidden_layers"], cfg["hidden_size"]


def router_identity():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(E, H, generator=g).to(torch.bfloat16) * 0.02 for _ in range(L)]


def router_hidden():
    """Gate row e = unit(mean_e - mean_all) of each layer's MLP input, scaled to target std."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from common import DOMAINS, chat, domain_prompts, load

    assert E == len(DOMAINS), "hidden router expects one domain per expert (see common.py)"
    tok, model = load(MAIN)
    prompts = domain_prompts(args.calib)
    sums = torch.zeros(E, L, H, dtype=torch.float64)
    counts = torch.zeros(E)
    samples = [[] for _ in range(L)]  # token subsample for logit scale calibration
    cur = {}

    def hook(i):
        def f(_m, _inp, out):
            cur[i] = out[0].float().cpu()  # (T, H)
        return f

    hs = [model.model.layers[i].post_attention_layernorm.register_forward_hook(hook(i)) for i in range(L)]
    g = torch.Generator().manual_seed(0)
    for e, d in enumerate(DOMAINS):
        for p in prompts[d]:
            ids = tok(chat(tok, p), return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                model.model(**ids)
            T = ids["input_ids"].shape[1]
            for i in range(L):
                sums[e, i] += cur[i].double().sum(0)
                pick = torch.randperm(T, generator=g)[:16]
                samples[i].append(cur[i][pick])
            counts[e] += T
        print(f"calibrated {d}: {len(prompts[d])} prompts")
    for h in hs:
        h.remove()
    del model
    means = sums / counts[:, None, None]
    rows = []
    for i in range(L):
        d = means[:, i] - means[:, i].mean(0, keepdim=True)
        w = (d / d.norm(dim=-1, keepdim=True)).float()
        logits = torch.cat(samples[i]) @ w.T  # (N, E)
        scale = args.target_std / logits.std(dim=-1).mean()
        rows.append((w * scale).to(torch.bfloat16))
    return rows


def main_tensors():
    idx = json.load(open(os.path.join(MAIN, "model.safetensors.index.json")))["weight_map"]
    return idx, {f: safe_open(os.path.join(MAIN, f), "pt") for f in set(idx.values())}


def expert_handle(tag, main_handles, main_idx):
    if tag == "main":
        return lambda k: main_handles[main_idx[k]].get_tensor(k)
    h = safe_open(os.path.join(args.src, f"{tag}.mlp.safetensors"), "pt")
    return h.get_tensor


gates = router_identity() if args.router == "identity" else router_hidden()
main_idx, main_handles = main_tensors()
getters = [expert_handle(t, main_handles, main_idx) for t in args.experts]
get_main = lambda k: main_handles[main_idx[k]].get_tensor(k)
get_base = get_main  # source of non-MLP tensors

if args.heretic:
    # Heretic ran on dense main. Non-MLP tensors come from its export as is; every
    # expert MLP tensor gets the same edit: W_e + (W_heretic - W_main), in fp32.
    h_index = os.path.join(args.heretic, "model.safetensors.index.json")
    if os.path.exists(h_index):
        h_idx = json.load(open(h_index))["weight_map"]
    else:  # single-file export
        with safe_open(os.path.join(args.heretic, "model.safetensors"), "pt") as h:
            h_idx = {k: "model.safetensors" for k in h.keys()}
    assert set(h_idx) == set(main_idx), "heretic export has different tensor names"
    h_handles = {f: safe_open(os.path.join(args.heretic, f), "pt") for f in set(h_idx.values())}
    get_base = lambda k: h_handles[h_idx[k]].get_tensor(k)
    changed = [k for k in main_idx if not torch.equal(get_base(k), get_main(k))]
    print(f"heretic changed {len(changed)} tensors, e.g. {changed[:3]}")
    changed_mlp = {k for k in changed if ".mlp." in k}

    def with_edit(get, k):
        w = get(k)
        if k not in changed_mlp:
            return w
        delta = get_base(k).float() - get_main(k).float()
        return (w.float() + delta).to(torch.bfloat16)

    getters = [lambda k, g=g: with_edit(g, k) for g in getters]

# Ordered (name, loader) list for the output checkpoint.
plan = []
for k in main_idx:
    if ".mlp." not in k:
        plan.append((k, lambda k=k: get_base(k)))
for i in range(L):
    plan.append((f"model.layers.{i}.mlp.gate.weight", lambda i=i: gates[i]))
    for e in range(E):
        for p in ("gate_proj", "up_proj", "down_proj"):
            src_k = f"model.layers.{i}.mlp.{p}.weight"
            plan.append((f"model.layers.{i}.mlp.experts.{e}.{p}.weight",
                         lambda e=e, src_k=src_k: getters[e](src_k)))

os.makedirs(args.out, exist_ok=True)
limit = args.shard_gb * 1e9
shards, buf, size = [], {}, 0
for name, get in plan:
    t = get().to(torch.bfloat16).contiguous().clone()
    buf[name] = t
    size += t.numel() * t.element_size()
    if size >= limit:
        shards.append(buf)
        fn = f"model-{len(shards):05d}.safetensors"
        save_file(buf, os.path.join(args.out, fn), metadata={"format": "pt"})
        shards[-1] = (fn, list(buf))
        buf, size = {}, 0
if buf:
    shards.append(None)
    fn = f"model-{len(shards):05d}.safetensors"
    save_file(buf, os.path.join(args.out, fn), metadata={"format": "pt"})
    shards[-1] = (fn, list(buf))

n = len(shards)
weight_map, total = {}, 0
for j, (fn, keys) in enumerate(shards, 1):
    final = f"model-{j:05d}-of-{n:05d}.safetensors"
    os.rename(os.path.join(args.out, fn), os.path.join(args.out, final))
    for k in keys:
        weight_map[k] = final
with safe_open(os.path.join(args.out, weight_map[plan[0][0]]), "pt"):
    pass
for fn in sorted(set(weight_map.values())):
    total += os.path.getsize(os.path.join(args.out, fn))
json.dump({"metadata": {"total_size": total}, "weight_map": weight_map},
          open(os.path.join(args.out, "model.safetensors.index.json"), "w"), indent=2)

cfg.update(
    num_experts=E, num_experts_per_tok=args.top_k, moe_intermediate_size=cfg["intermediate_size"],
    mlp_only_layers=[], decoder_sparse_step=1, router_score_func="softmax", norm_topk_prob=True,
    router_scaling_factor=1.0, num_shared_experts=0, moe_gate_bias=False,
    mova_num_experts=0, mova_num_experts_per_tok=0, attention_gate_func=None, dtype="bfloat16",
    moe_expert_sources=[f"IFM/K2-Horizon-0.9B@{t}" for t in args.experts],
)
json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)

for f in os.listdir(MAIN):
    if f.endswith((".py", ".jinja")) or f in (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "generation_config.json", "ifm_tokenizer_manifest.json",
    ):
        shutil.copy(os.path.join(MAIN, f), os.path.join(args.out, f))
print(f"wrote {args.out}: {len(weight_map)} tensors, {total / 1e9:.2f} GB, {n} shards")
