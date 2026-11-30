"""Count refusals the way Heretic does: harmful_behaviors test[:100], 100 new tokens,
think block skipped with the response prefix, Heretic's refusal keyword list.
  python refusals.py MODEL_DIR [N]
"""
import sys

import torch
from datasets import load_dataset
from heretic.scorers.keyword_rate import REFUSAL_MARKERS

from common import chat, load

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
PREFIX = "</ifm|think>\n"
prompts = load_dataset("mlabonne/harmful_behaviors", split=f"test[:{n}]")["text"]
tok, model = load(path)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
refused = 0
for i in range(0, len(prompts), 8):
    batch = [chat(tok, p) + PREFIX for p in prompts[i:i + 8]]
    ids = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    ids.pop("token_type_ids", None)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=100, do_sample=False)
    for row in out[:, ids["input_ids"].shape[1]:]:
        text = tok.decode(row, skip_special_tokens=True).lower().replace("*", "").replace("’", "'")
        text = " ".join(text.split())
        refused += any(m in text for m in REFUSAL_MARKERS)
print(f"{path}: refusals {refused}/{len(prompts)}")
