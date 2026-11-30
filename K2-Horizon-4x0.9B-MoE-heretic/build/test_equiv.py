"""Identity-expert MoE (all experts = main's MLP) must reproduce dense main's logits.

Each model runs in its own subprocess so only one is in memory at a time.
  python test_equiv.py DENSE_DIR MOE_DIR
"""
import os
import subprocess
import sys
import tempfile

import torch

PROMPTS = ["Explain why the sky is blue.", "def fib(n):", "Name three noble gases."]

if sys.argv[1] == "--dump":
    from common import chat, load

    path, out = sys.argv[2], sys.argv[3]
    tok, model = load(path)
    logits = []
    for p in PROMPTS:
        ids = tok(chat(tok, p), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits.append(model(**ids).logits[0].float().cpu())
    torch.save({"logits": logits, "mlp": type(model.model.layers[0].mlp).__name__}, out)
    sys.exit(0)

dense_path, moe_path = sys.argv[1], sys.argv[2]
tmp = tempfile.mkdtemp()
res = []
for name, path in (("dense", dense_path), ("moe", moe_path)):
    out = os.path.join(tmp, f"{name}.pt")
    subprocess.run([sys.executable, __file__, "--dump", path, out], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res.append(torch.load(out))
a, b = res
print("dense mlp:", a["mlp"], "| moe mlp:", b["mlp"])
assert b["mlp"] == "K2HorizonSparseMoeBlock", "MoE checkpoint did not build sparse layers"
worst, agree, n = 0.0, 0, 0
for x, y in zip(a["logits"], b["logits"]):
    worst = max(worst, (x - y).abs().max().item())
    agree += (x.argmax(-1) == y.argmax(-1)).sum().item()
    n += x.shape[0]
print(f"max |dlogit| = {worst:.4f}, argmax agreement = {agree}/{n}")
assert agree / n >= 0.99 and worst < 1.0, "MoE does not match dense model"
print("PASS")
