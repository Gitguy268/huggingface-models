"""Weight-space merge of LoRA runs: fuse each adapter into the base and average the
weights (w * fused_a + (1-w) * fused_b), saved as an mlx model folder.
  python scripts/merge_lora.py runs/lora-v1 runs/lora-best 0.5 models/k2-merge"""
import json, os, shutil, sys
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load

a, b, w, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]


def fused(adapter):
    model, _ = load("models/k2-mlx", adapter_path=adapter)
    fl = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(__import__("mlx.utils", fromlist=["tree_unflatten"]).tree_unflatten(fl))
    p = dict(tree_flatten(model.parameters()))
    mx.eval(p)
    return p

pa = fused(a)
pb = fused(b)
merged = {k: (w * pa[k].astype(mx.float32) + (1 - w) * pb[k].astype(mx.float32)).astype(mx.bfloat16) for k in pa}
os.makedirs(out, exist_ok=True)
mx.save_safetensors(os.path.join(out, "model.safetensors"), merged, metadata={"format": "mlx"})
for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]:
    shutil.copy(os.path.join("models/k2-mlx", f), out)
json.dump({"a": a, "b": b, "weight_a": w}, open(os.path.join(out, "merge.json"), "w"))
print("merged", len(merged), "tensors ->", out)
