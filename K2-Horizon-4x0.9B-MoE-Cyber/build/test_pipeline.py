"""Pre-training check of the post-training path, without training.

Makes a LoRA adapter with small random weights (same layout train.py writes) in work/test-adapters,
fuses it with `mlx_lm fuse`, and checks:
  1. every fused weight equals base + scale * (B @ A), the same update the training forward pass
     applies (x @ A^T @ B^T * scale), per layer and per expert;
  2. the adapter-applied model and the fused model give the same next tokens (bf16 noise only).
run.sh check then exports the fused test model to HF and runs parity.py on it, so
fuse -> export -> transformers is proven before the real run.
"""
import glob, json, os, subprocess, sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

OUT = "work/test-adapters"
FUSED = "work/test-fused-mlx"
KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj"]
SCALE = 2.0


def load_w(d):
    w = {}
    for f in sorted(glob.glob(f"{d}/model*.safetensors")):
        if not os.path.basename(f).startswith("._"):
            w.update(mx.load(f))
    return w


mx.random.seed(1)
model, tok = load("work/base-mlx", trust_remote_code=True)
model.freeze()
lora = {"rank": 16, "scale": SCALE, "dropout": 0.0, "keys": KEYS}
linear_to_lora_layers(model, len(model.layers), lora)
ids = tok.encode("<|ifm|im_start|>user\nWhat is a firewall? Explain briefly.<|ifm|im_end|>"
                 "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\nA firewall")
base = np.array(model(mx.array([ids]))[0].astype(mx.float32))   # lora_b starts at zero = base model
upd = [(k, (mx.random.normal(v.shape) * 0.002).astype(v.dtype))
       for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]
model.load_weights(upd, strict=False)
adapters = dict(tree_flatten(model.trainable_parameters()))
os.makedirs(OUT, exist_ok=True)
mx.save_safetensors(f"{OUT}/adapters.safetensors", adapters)
json.dump({"fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": lora},
          open(f"{OUT}/adapter_config.json", "w"), indent=2)
ref = np.array(model(mx.array([ids]))[0].astype(mx.float32))
del model; mx.clear_cache()

if not os.path.exists(f"{FUSED}/config.json"):
    subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", "work/base-mlx", "--adapter-path", OUT,
                    "--save-path", FUSED, "--trust-remote-code"], check=True)

# 1. weight-level check
bw, fw = load_w("work/base-mlx"), load_w(FUSED)
assert set(bw) == set(fw), sorted(set(bw) ^ set(fw))[:5]
checked, worst, changed = 0, 0.0, 0
for k in bw:
    pre = k[:-len(".weight")]
    a_key, b_key = f"{pre}.lora_a", f"{pre}.lora_b"
    if a_key in adapters:
        A, B = adapters[a_key], adapters[b_key]
        delta = (SCALE * B) @ A if A.ndim == 3 else (SCALE * B.T) @ A.T
        expect = bw[k] + delta.astype(bw[k].dtype)
        d = float(mx.abs(expect.astype(mx.float32) - fw[k].astype(mx.float32)).max())
        worst = max(worst, d); checked += 1
        changed += not mx.array_equal(bw[k], fw[k]).item()
    else:
        assert mx.array_equal(bw[k], fw[k]).item(), f"{k} changed but has no adapter"
n_expected = len(KEYS) * len([k for k in bw if k.endswith("self_attn.q_proj.weight")])
assert checked == n_expected, (checked, n_expected)
print(f"weights: {checked} LoRA tensors checked (incl. per-expert), {changed} changed, max |fused - expected| = {worst:.2e}")
assert worst < 1e-2 and changed == checked

# 2. output check
fused, _ = load(FUSED, trust_remote_code=True)
got = np.array(fused(mx.array([ids]))[0].astype(mx.float32))
agree = float((ref.argmax(-1) == got.argmax(-1)).mean())
diff = float(np.abs(ref - got).max())
moved = float(np.abs(ref - base).max())
print(json.dumps({"adapter_vs_fused_top1": agree, "max_abs_diff": diff, "adapter_effect_max_abs": moved}))
assert moved > 2 * diff, "test adapter barely changes the model; the check would prove nothing"
assert agree >= 0.9, "fused model does not match the adapter-applied model"
print("FUSE CHECK OK")
