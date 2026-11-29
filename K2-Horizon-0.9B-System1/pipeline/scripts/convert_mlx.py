"""Turn the k2_horizon checkpoint into an mlx-lm "llama" model folder.

With K2-Horizon-0.9B's config (dense, no qk-norm, 1 norm group, full rope
head dim, no attention gate) the HF code path is exactly Llama, so only the
config changes. Weights are hard-linked, not copied.
Usage: python scripts/convert_mlx.py upstream models/k2-mlx [chat_template.jinja]
"""
import json, os, shutil, sys

src, dst = sys.argv[1], sys.argv[2]
template = sys.argv[3] if len(sys.argv) > 3 else os.path.join(src, "chat_template.jinja")
c = json.load(open(os.path.join(src, "config.json")))

# Refuse anything that would leave the plain-Llama path.
assert c["num_experts"] == 0 and not c["query_key_norm"], "not a dense Llama-shaped config"
assert c.get("layernorm_num_groups", 1) == 1 and c.get("attention_gate_func") is None
assert c.get("rope_head_dim") in (None, c["head_dim"]) and not c["tie_word_embeddings"]
rp = c["rope_parameters"]
assert rp["rope_type"] == "yarn" and rp.get("truncate", True)

out = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": c["hidden_size"],
    "intermediate_size": c["intermediate_size"],
    "num_hidden_layers": c["num_hidden_layers"],
    "num_attention_heads": c["num_attention_heads"],
    "num_key_value_heads": c["num_key_value_heads"],
    "head_dim": c["head_dim"],
    "rms_norm_eps": c["rms_norm_eps"],
    "vocab_size": c["vocab_size"],
    "max_position_embeddings": c["max_position_embeddings"],
    "rope_theta": c["rope_theta"],
    "rope_scaling": {
        "type": "yarn", "rope_type": "yarn",
        "factor": rp["factor"],
        "original_max_position_embeddings": rp["original_max_position_embeddings"],
        "beta_fast": rp["beta_fast"], "beta_slow": rp["beta_slow"],
    },
    "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False,
    "bos_token_id": 0,
    "eos_token_id": [1, 64019],  # <|endoftext|>, <|ifm|im_end|>
    "pad_token_id": c["pad_token_id"],
    "torch_dtype": "bfloat16",
}
os.makedirs(dst, exist_ok=True)
json.dump(out, open(os.path.join(dst, "config.json"), "w"), indent=2)
for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
          "model.safetensors.index.json"]:
    shutil.copy(os.path.join(src, f), dst)
shutil.copy(template, os.path.join(dst, "chat_template.jinja"))
w = "model-00000-of-00001.safetensors"
if not os.path.exists(os.path.join(dst, w)):
    os.link(os.path.join(src, w), os.path.join(dst, w))
print("wrote", dst)
