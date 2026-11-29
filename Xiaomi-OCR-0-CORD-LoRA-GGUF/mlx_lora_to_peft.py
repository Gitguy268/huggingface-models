"""Convert an mlx-lm / mlx-vlm LoRA adapter to a Hugging Face PEFT adapter folder.

MLX:  y = x W^T + scale * (x @ lora_a) @ lora_b     lora_a: (in, r)   lora_b: (r, out)
PEFT: y = x W^T + (alpha / r) * x A^T B^T            A: (r, in)        B: (out, r)
So A = lora_a^T, B = lora_b^T, alpha = scale * r.

usage: python mlx_lora_to_peft.py MLX_DIR WEIGHTS_FILE OUT_DIR BASE_MODEL_ID [BASE_REVISION]
MLX-VLM names "language_model.model.layers.N.x" become HF "model.language_model.layers.N.x".
"""
import json, os, re, sys
import numpy as np
from safetensors.numpy import load_file, save_file

src, wfile, out, base_id = sys.argv[1:5]
base_rev = sys.argv[5] if len(sys.argv) > 5 else None
cfg = json.load(open(os.path.join(src, "adapter_config.json")))
lp = cfg["lora_parameters"]
r, scale = int(lp["rank"]), float(lp["scale"])
w = load_file(os.path.join(src, wfile))

def hf_name(n):
    m = re.match(r"language_model\.model\.(layers\..*)$", n)
    if not m:
        raise SystemExit("unexpected key " + n)
    return "model.language_model." + m.group(1)

tensors, mods = {}, set()
for k, v in w.items():
    mod, kind = k.rsplit(".", 1)
    name = hf_name(mod)
    mods.add(name)
    v = v.astype(np.float32)
    if kind == "lora_a":
        assert v.shape[1] == r, (k, v.shape)
        tensors[f"base_model.model.{name}.lora_A.weight"] = np.ascontiguousarray(v.T)
    elif kind == "lora_b":
        assert v.shape[0] == r, (k, v.shape)
        tensors[f"base_model.model.{name}.lora_B.weight"] = np.ascontiguousarray(v.T)
    else:
        raise SystemExit("unexpected key " + k)
assert len(mods) == len(lp["keys"]), (len(mods), len(lp["keys"]))
assert all(f"base_model.model.{m}.lora_{x}.weight" in tensors for m in mods for x in "AB")
leaf = sorted({m.rsplit(".", 1)[1] for m in mods})
os.makedirs(out, exist_ok=True)
save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
json.dump({
    "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_id, "revision": base_rev,
    "r": r, "lora_alpha": scale * r, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
    "use_rslora": False, "use_dora": False, "modules_to_save": None, "inference_mode": True,
    "target_modules": sorted(mods),
}, open(os.path.join(out, "adapter_config.json"), "w"), indent=1)
print(f"{len(mods)} modules ({', '.join(leaf)}), r={r}, alpha={scale * r} -> {out}")
