"""Load a K2-Horizon checkpoint and show what it emits right after the <ifm|think> opener."""
import sys

import torch

from common import chat, load

path = sys.argv[1] if len(sys.argv) > 1 else "src/main"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
tok, model = load(path)
prompt = chat(tok, "What is 17 + 25? Answer briefly.")
print("PROMPT TAIL:", repr(prompt[-80:]))
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=n, do_sample=False)
text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
print("OUTPUT:", repr(text))
