"""HF reference half of the parity gate (runs in ~/.venvs/k2-ref).
Writes last-position logits and token ids for each prompt to runs/parity_hf.npz."""
import sys, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
src = sys.argv[1]
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, trust_remote_code=True).to("mps").eval()
short = tok.apply_chat_template([{"role": "user", "content": "Explain why the sky is blue in two sentences."}],
                                add_generation_prompt=True, tokenize=False, reasoning_effort="high")
filler = open(src + "/APPENDIX.md").read()
long = (filler + "\n\n") * 4 + "\nQuestion: which GPU memory is a practical minimum for a smoke test? Answer:"
out = {}
for name, text in [("short", short), ("long", long)]:
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    if name == "long":
        ids = torch.cat([torch.tensor([[0]]), ids], 1)
    with torch.inference_mode():
        lg = model(input_ids=ids.to("mps")).logits[0].float().cpu().numpy()
    pos = np.unique(np.linspace(0, ids.shape[1] - 1, 64).astype(int))
    out[name + "_ids"] = ids[0].numpy(); out[name + "_pos"] = pos; out[name + "_logits"] = lg[pos]
    print(name, ids.shape[1], "tokens")
np.savez("runs/parity_hf.npz", **out)
