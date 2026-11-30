"""Compare transformers (the model's own code) with the MLX port on the same token ids.

  python scripts/parity.py HF_DIR MLX_DIR --layers 6 --dtype float32   # exact path check, low memory
  python scripts/parity.py HF_DIR MLX_DIR --dtype bfloat16              # whole model, bf16

fp32 on a truncated model checks every code path (attention, YaRN rope, router, experts,
norms, lm_head) to float precision while fitting in 16 GB. The bf16 run checks the whole
model: top-1 agreement and per-text NLL must match closely.
"""
import argparse, gc, glob, importlib.util, json, os, sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("hf_dir")
ap.add_argument("mlx_dir")
ap.add_argument("--layers", type=int, default=0, help="0 = all layers")
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--out", default="work/logs/parity.json")
a = ap.parse_args()

TEXTS = [
    [{"role": "user", "content": "Explain how a SQL injection works and how parameterized queries stop it."}],
    [{"role": "user", "content": "What does MITRE ATT&CK technique T1059 cover? Give two detection ideas."}],
    [{"role": "user", "content": "Write a Sigma rule idea for detecting suspicious PowerShell download cradles."}],
    [{"role": "user", "content": "Summarise the difference between symmetric and asymmetric encryption."}],
    [{"role": "user", "content": "How should a SOC triage an alert for possible credential dumping on a Windows server?"}],
    [{"role": "user", "content": "What is the capital of the Netherlands, and why is The Hague also important?"}],
]
PLAIN = ("The firewall logs showed repeated connection attempts from a single address over port 22. "
         "The analyst correlated the timestamps with authentication failures in the SSH daemon logs, "
         "then blocked the address and opened a ticket to review exposed management services.")


def token_lists():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.mlx_dir)
    out = []
    for msgs in TEXTS:
        text = tok.apply_chat_template(msgs + [{"role": "assistant", "think": "", "content": "Here is a short answer."}],
                                       tokenize=False, add_generation_prompt=False)
        ids = tok.encode(text, add_special_tokens=False)
        out.append(list(ids))
    out.append([0] + tok.encode(PLAIN, add_special_tokens=False))
    return out


def run_hf(ids_list):
    import torch
    from transformers import AutoModelForCausalLM
    kw = {"num_hidden_layers": a.layers} if a.layers else {}
    m = AutoModelForCausalLM.from_pretrained(a.hf_dir, trust_remote_code=True, dtype=getattr(torch, a.dtype), **kw)
    m.eval()
    res = []
    with torch.no_grad():
        for ids in ids_list:
            res.append(m(torch.tensor([ids])).logits[0].float().numpy())
    del m; gc.collect()
    return res


def run_mlx(ids_list):
    import mlx.core as mx
    from mlx.utils import tree_map
    cfg = json.load(open(os.path.join(a.mlx_dir, "config.json")))
    spec = importlib.util.spec_from_file_location("k2mlx", os.path.join(a.mlx_dir, cfg["model_file"]))
    arch = importlib.util.module_from_spec(spec); spec.loader.exec_module(arch)
    if a.layers:
        cfg["num_hidden_layers"] = a.layers
    model = arch.Model(arch.ModelArgs.from_dict(cfg))
    w = {}
    for f in sorted(glob.glob(os.path.join(a.mlx_dir, "model*.safetensors"))):
        if not os.path.basename(f).startswith("._"):
            w.update(mx.load(f))
    w = model.sanitize(w)
    if a.layers:
        w = {k: v for k, v in w.items()
             if not k.startswith("model.layers.") or int(k.split(".")[2]) < a.layers}
    dt = getattr(mx, a.dtype)
    model.load_weights([(k, v.astype(dt)) for k, v in w.items()], strict=True)
    mx.eval(model.parameters())
    res = []
    for ids in ids_list:
        res.append(np.array(model(mx.array([ids]))[0].astype(mx.float32)))
    return res


def nll(logits, ids):
    x = logits[:-1] - logits[:-1].max(-1, keepdims=True)
    lp = x - np.log(np.exp(x).sum(-1, keepdims=True))
    return float(-lp[np.arange(len(ids) - 1), ids[1:]].mean())


ids_list = token_lists()
hf = run_hf(ids_list)
ml = run_mlx(ids_list)
agree = np.concatenate([(h.argmax(-1) == m.argmax(-1)) for h, m in zip(hf, ml)])
maxdiff = max(float(np.abs(h - m).max()) for h, m in zip(hf, ml))
nll_hf = [nll(h, i) for h, i in zip(hf, ids_list)]
nll_ml = [nll(m, i) for m, i in zip(ml, ids_list)]
rel = max(abs(x - y) / max(x, 1e-6) for x, y in zip(nll_hf, nll_ml))
res = {"hf_dir": a.hf_dir, "mlx_dir": a.mlx_dir, "layers": a.layers or "all", "dtype": a.dtype,
       "positions": int(agree.size), "top1_agree": float(agree.mean()), "max_abs_logit_diff": maxdiff,
       "nll_hf": nll_hf, "nll_mlx": nll_ml, "max_rel_nll_diff": rel}
if a.dtype == "float32":
    ok = res["top1_agree"] >= 0.999 and maxdiff < 0.05 and rel < 1e-3
else:
    ok = res["top1_agree"] >= 0.95 and rel < 0.02
res["pass"] = bool(ok)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("nll_")}, indent=2))
sys.exit(0 if ok else 1)
