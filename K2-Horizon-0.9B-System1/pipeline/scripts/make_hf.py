"""Write the fused weights back into the original k2_horizon release layout.
The tensor names already match upstream (Llama naming), so this copies weights
under upstream's shard name and checks every name/shape/dtype against upstream."""
import json, os, shutil, sys
from safetensors import safe_open
from safetensors.numpy import save_file  # noqa
import mlx.core as mx

src, dst = sys.argv[1], sys.argv[2]
up = "upstream"
os.makedirs(dst, exist_ok=True)
w = {}
for f in sorted(os.listdir(src)):
    if f.endswith(".safetensors"):
        w.update(mx.load(os.path.join(src, f)))
ref = {}
with safe_open(f"{up}/model-00000-of-00001.safetensors", "np") as fh:  # names/shapes only
    for k in fh.keys():
        ref[k] = fh.get_slice(k).get_shape()
assert set(w) == set(ref), (set(w) ^ set(ref))
for k, s in ref.items():
    assert list(w[k].shape) == list(s), (k, w[k].shape, s)
    assert w[k].dtype == mx.bfloat16, (k, w[k].dtype)
shard = "model-00000-of-00001.safetensors"
mx.save_safetensors(os.path.join(dst, shard), w, metadata={"format": "pt"})
idx = json.load(open(f"{up}/model.safetensors.index.json"))
json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
for f in ["config.json", "configuration_k2_horizon.py", "modeling_k2_horizon.py", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json"]:
    shutil.copy(f"{up}/{f}", dst)
shutil.copy("chat_template.jinja", dst)
json.dump({"bos_token_id": 0, "eos_token_id": [1, 64019], "pad_token_id": 64255,
           "do_sample": True, "temperature": 0.6, "top_p": 0.95},
          open(os.path.join(dst, "generation_config.json"), "w"), indent=2)
print("hf layout ok:", len(w), "tensors")
