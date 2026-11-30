"""Build the Spot Snake d1-2B browser graph from LiquidAI/d1-2B-ONNX decoder_q4f16.

The fine-tune changed only the last block's feed-forward (rank-8 LoRA merged into
w1/w3/w2). This re-quantizes those three merged weights with the same MatMulNBits
layout (gate/up int4, down int8, block 32, with zero points) and writes them over the
base bytes in a copy of decoder_q4f16.onnx_data. The graph file is unchanged.

  python d1_patch.py BASE_ONNX_DIR CKPT_DIR OUT_DIR [--check-only]
SPDX-License-Identifier: Apache-2.0"""
import shutil, sys
from pathlib import Path
import numpy as np, onnx, torch
from safetensors import safe_open
import onnxruntime.capi._pybind_state as C

base, ckpt, out = map(Path, sys.argv[1:4])
check_only = "--check-only" in sys.argv
graph = base / "decoder_q4f16.onnx"
m = onnx.load(str(graph), load_external_data=False)
inits = {t.name: t for t in m.graph.initializer}
nodes = {n.name: n for n in m.graph.node}
LAYER = 23
TARGETS = {"w1": f"/model/layers.{LAYER}/mlp/gate_proj/MatMul_Q4", "w3": f"/model/layers.{LAYER}/mlp/up_proj/MatMul_Q4",
           "w2": f"/model/layers.{LAYER}/mlp/down_proj/MatMul_Q8"}
data_path = base / "decoder_q4f16.onnx_data"

def read(t, path):
    meta = {e.key: e.value for e in t.external_data}
    with open(path, "rb") as f:
        f.seek(int(meta["offset"])); raw = f.read(int(meta["length"]))
    dtype = {2: np.uint8, 10: np.float16}[t.data_type]
    return np.frombuffer(raw, dtype).reshape(t.dims), int(meta["offset"])

def attrs(n): return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}

def dequant(q, scale, zp, bits, K):
    N, nb, _ = q.shape
    if bits == 4:
        v = np.stack([q & 15, q >> 4], -1).reshape(N, nb, -1)
        z = np.stack([zp & 15, zp >> 4], -1).reshape(N, -1)[:, :nb]
    else:
        v, z = q, zp
    return ((v.astype(np.float32) - z[..., None]) * scale.astype(np.float32)[..., None]).reshape(N, -1)[:, :K]

def quant(w, bits, block):
    N, K = w.shape
    nb = (K + block - 1) // block
    q = np.zeros((N, nb, block * bits // 8), np.uint8)
    scale = np.zeros((N, nb), np.float32)
    zp = np.zeros((N, (nb + 1) // 2) if bits == 4 else (N, nb), np.uint8)
    fn = C.quantize_matmul_4bits if bits == 4 else C.quantize_matmul_8bits
    fn(q, np.ascontiguousarray(w.T), scale, zp, block, N, K, False)  # source is MatMul B, [K, N]
    return q, scale.astype(np.float16), zp

st = safe_open(str(ckpt / "model-00004-of-00004.safetensors"), "pt")
ad = safe_open(str(ckpt / "adapter/adapter.safetensors"), "pt")
patches = []
for w, node_name in TARGETS.items():
    n = nodes[node_name]; a = attrs(n)
    qt, st_, zt = (inits[x] for x in n.input[1:4])
    q0, off_q = read(qt, data_path); s0, off_s = read(st_, data_path); z0, off_z = read(zt, data_path)
    merged = st.get_tensor(f"model.language_model.layers.{LAYER}.feed_forward.{w}.weight").float().numpy()
    lora = (ad.get_tensor(f"{w}.b").float() @ ad.get_tensor(f"{w}.a").float() * 2.0).numpy()
    base_w = merged - lora
    d0 = dequant(q0, s0, z0, a["bits"], a["K"])
    rel = lambda x: float(np.abs(d0 - x).mean() / np.abs(x).mean())
    print(f"{w}: ONNX base vs our base {rel(base_w):.4f}, vs merged {rel(merged):.4f}, LoRA/weight {np.abs(lora).mean()/np.abs(merged).mean():.4f}")
    q1, s1, z1 = quant(merged, a["bits"], a["block_size"])
    # sanity: our quantizer reproduces the base bytes' error level on the base weights
    qb, sb, zb = quant(base_w, a["bits"], a["block_size"])
    print(f"   requantized base matches LiquidAI bytes: q {np.mean(qb == q0):.4f} zp {np.mean(zb == z0):.4f}, "
          f"merged roundtrip error {float(np.abs(dequant(q1, s1, z1, a['bits'], a['K']) - merged).mean() / np.abs(merged).mean()):.4f}")
    patches += [(off_q, q1), (off_s, s1), (off_z, z1)]
if check_only: sys.exit()
out.mkdir(parents=True, exist_ok=True)
shutil.copy(graph, out / graph.name)
shutil.copy(data_path, out / data_path.name)
with open(out / data_path.name, "r+b") as f:
    for off, arr in patches:
        f.seek(off); f.write(arr.tobytes())
print("wrote", out)
