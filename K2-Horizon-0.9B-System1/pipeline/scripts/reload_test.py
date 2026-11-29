"""Greedy 5-prompt reload test across exports. Prints the first 60 chars of each answer."""
import json, subprocess, sys
PROMPTS = ["What is 17*23?", "What's the capital of Australia?", "Write a haiku about a black labrador.",
           "Solve for x: 3x + 7 = 22. Put the answer in \\boxed{}.", "Give me one tip for sleeping better."]
which = sys.argv[1]
out = []
if which.startswith("mlx:"):
    from mlx_lm import load, generate
    m, t = load(which[4:])
    for p in PROMPTS:
        ids = t.encode(t.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        out.append(generate(m, t, ids, max_tokens=48))
elif which.startswith("hf:"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = which[3:]
    t = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, trust_remote_code=True).to("mps").eval()
    for p in PROMPTS:
        enc = t.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_dict=True, return_tensors="pt")
        enc = {k: v.to("mps") for k, v in enc.items() if k != "token_type_ids"}
        o = m.generate(**enc, max_new_tokens=48, do_sample=False, eos_token_id=[1, 64019])
        out.append(t.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
elif which.startswith("gguf:"):
    from mlx_lm.utils import load_tokenizer
    from pathlib import Path
    t = load_tokenizer(Path("models/k2-mlx"))
    for p in PROMPTS:
        s = t.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        r = subprocess.run(["llama-completion", "-m", which[5:], "-p", s, "-n", "48", "--temp", "0", "-no-cnv",
                            "--no-display-prompt", "-ngl", "99"], capture_output=True, text=True)
        out.append(r.stdout)
for o in out:
    print(repr(o.strip()[:60]))
