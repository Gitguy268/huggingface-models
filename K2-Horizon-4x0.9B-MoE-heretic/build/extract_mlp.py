"""Keep only the MLP tensors of a K2-Horizon checkpoint (saves ~0.85 GB per expert)."""
import sys, json, os
from safetensors import safe_open
from safetensors.torch import save_file
src, out = sys.argv[1], sys.argv[2]
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
tensors = {}
for f in sorted(set(idx.values())):
    with safe_open(os.path.join(src, f), "pt") as h:
        for k in h.keys():
            if ".mlp." in k:
                tensors[k] = h.get_tensor(k)
assert len(tensors) == 28 * 3, len(tensors)
save_file(tensors, out, metadata={"format": "pt"})
print(out, len(tensors))
