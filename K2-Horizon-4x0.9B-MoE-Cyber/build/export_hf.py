"""MLX (stacked switch_mlp) -> transformers layout (experts.E.*), plus repo files.

  python scripts/export_hf.py SRC_MLX_DIR OUT_DIR            # export
  python scripts/export_hf.py --compare A_DIR B_DIR           # bit-compare two HF folders

Config, modeling code and tokenizer come from work/base-hf (the original repo);
chat_template.jinja is the project's none-default template.
"""
import glob, json, os, shutil, sys

import mlx.core as mx

BASE = "work/base-hf"
SHARD_BYTES = 2_000_000_000


def load_dir(d):
    w = {}
    for f in sorted(glob.glob(os.path.join(d, "model*.safetensors"))):
        if os.path.basename(f).startswith("._"):
            continue
        w.update(mx.load(f))
    return w


def compare(a, b):
    wa, wb = load_dir(a), load_dir(b)
    assert set(wa) == set(wb), (sorted(set(wa) ^ set(wb)))[:10]
    bad = [k for k in wa if wa[k].dtype != wb[k].dtype or wa[k].shape != wb[k].shape
           or not mx.array_equal(wa[k], wb[k]).item()]
    print(f"{len(wa)} tensors, {len(bad)} differ", bad[:5])
    return not bad


def export(src, out):
    cfg = json.load(open(os.path.join(BASE, "config.json")))
    n_exp = cfg["num_experts"]
    w = load_dir(src)
    if any(".scales" in k for k in w):
        sys.exit("source is quantized; export needs the bf16 fused model")
    hf = {}
    for k, v in w.items():
        if ".mlp.switch_mlp." in k:
            pre, m = k.split(".mlp.switch_mlp.")
            proj = m.split(".")[0]
            assert v.shape[0] == n_exp, (k, v.shape)
            for e in range(n_exp):
                hf[f"{pre}.mlp.experts.{e}.{proj}.weight"] = v[e]
        else:
            hf[k] = v
    order = list(json.load(open(os.path.join(BASE, "model.safetensors.index.json")))["weight_map"])
    assert set(order) == set(hf), sorted(set(order) ^ set(hf))[:10]
    for k in order:
        assert hf[k].dtype == mx.bfloat16, (k, hf[k].dtype)

    os.makedirs(out, exist_ok=True)
    shards, cur, size = [], {}, 0
    for k in order:
        nb = hf[k].nbytes
        if cur and size + nb > SHARD_BYTES:
            shards.append(cur); cur, size = {}, 0
        cur[k] = hf[k]; size += nb
    shards.append(cur)
    wmap, total = {}, 0
    for i, s in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(os.path.join(out, name), s, metadata={"format": "pt"})
        for k, v in s.items():
            wmap[k] = name; total += v.nbytes
    json.dump({"metadata": {"total_size": total}, "weight_map": wmap},
              open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)

    for f in ["config.json", "configuration_k2_horizon.py", "modeling_k2_horizon.py", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json", "ifm_tokenizer_manifest.json"]:
        shutil.copy(os.path.join(BASE, f), out)
    shutil.copy("chat_template.jinja", out)
    json.dump({"bos_token_id": 0, "eos_token_id": [1, 64019], "pad_token_id": cfg["pad_token_id"]},
              open(os.path.join(out, "generation_config.json"), "w"), indent=2)
    print(f"wrote {out}: {len(order)} tensors in {len(shards)} shards, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    export(sys.argv[1], sys.argv[2])
