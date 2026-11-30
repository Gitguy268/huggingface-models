"""Prove a PyTorch (Modal) LoRA checkpoint means the same thing in MLX, before spending GPU money.

Builds the transformers model (6 layers, fp32) with torch_lora LoRA, sets random A/B, exports with
to_mlx(), loads that into MLX with the same LoRA layout and compares logits. Also checks the
optimizer-state round trip (to_mlx -> from_mlx).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import mlx.core as mx
from transformers import AutoModelForCausalLM
import torch_lora as L

N = 6
torch.manual_seed(0)
hf = AutoModelForCausalLM.from_pretrained("work/base-hf", trust_remote_code=True, dtype=torch.float32, num_hidden_layers=N)
L.add_lora(hf, 16, 2.0, 0.0)
for _, mods, _ in L.lora_params(hf):
    for m in mods:
        m.B.data.normal_(0, 0.01)
hf.eval()
from transformers import AutoTokenizer
ids = AutoTokenizer.from_pretrained("work/base-mlx").encode(
    "<|begin_of_text|><|ifm|im_start|>user\nHow do I detect a port scan?<|ifm|im_end|><|ifm|im_start|>assistant\n", add_special_tokens=False)
with torch.no_grad():
    ref = hf(torch.tensor([ids])).logits[0].numpy()
params = [p for _, mods, _ in L.lora_params(hf) for m in mods for p in (m.A, m.B)]
fake_state = {p: {"m": torch.randn_like(p), "v": torch.rand_like(p)} for p in params}
ad, st = L.to_mlx(hf, fake_state)

# optimizer/adapter round trip
hf2 = AutoModelForCausalLM.from_pretrained("work/base-hf", trust_remote_code=True, dtype=torch.float32, num_hidden_layers=N)
L.add_lora(hf2, 16, 2.0, 0.0)
st2 = L.from_mlx(hf2, ad, st)
p2 = [p for _, mods, _ in L.lora_params(hf2) for m in mods for p in (m.A, m.B)]
assert all(torch.equal(a, b) for a, b in zip(params, p2)), "adapter round trip differs"
assert all(torch.equal(fake_state[a]["m"], st2[b]["m"]) and torch.equal(fake_state[a]["v"], st2[b]["v"])
           for a, b in zip(params, p2)), "optimizer round trip differs"
del hf2

# MLX side
import importlib.util
from mlx_lm.tuner.utils import linear_to_lora_layers
cfg = json.load(open("work/base-mlx/config.json")); cfg["num_hidden_layers"] = N
spec = importlib.util.spec_from_file_location("k2", "work/base-mlx/k2_horizon_mlx.py")
arch = importlib.util.module_from_spec(spec); spec.loader.exec_module(arch)
model = arch.Model(arch.ModelArgs.from_dict(cfg))
w = {}
for f in sorted(os.listdir("work/base-mlx")):
    if f.startswith("model") and f.endswith(".safetensors"):
        w.update(mx.load(f"work/base-mlx/{f}"))
w = {k: v.astype(mx.float32) for k, v in model.sanitize(w).items()
     if not k.startswith("model.layers.") or int(k.split(".")[2]) < N}
model.load_weights(list(w.items()), strict=True)
model.freeze()
keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj"]
linear_to_lora_layers(model, N, {"rank": 16, "scale": 2.0, "dropout": 0.0, "keys": keys})
from mlx.utils import tree_flatten
want = dict(tree_flatten(model.trainable_parameters()))
assert set(want) == set(ad), sorted(set(want) ^ set(ad))[:6]
for k, v in ad.items():
    assert tuple(want[k].shape) == v.shape, (k, want[k].shape, v.shape)
model.load_weights([(k, mx.array(v)) for k, v in ad.items()], strict=False)
got = np.array(model(mx.array([ids]))[0])
moved = float(np.abs(ref).max())
d = float(np.abs(ref - got).max()); agree = float((ref.argmax(-1) == got.argmax(-1)).mean())
print(json.dumps({"keys": len(ad), "top1_agree": agree, "max_abs_logit_diff": d}))
assert agree == 1.0 and d < 0.02, "torch LoRA and MLX LoRA disagree"
print("LORA MAPPING OK")
