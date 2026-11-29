# K2-Horizon MoE architecture for mlx-lm (loaded through config.json "model_file").
#
# Matches the transformers code shipped with Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic
# (modeling_k2_horizon.py) for the configs used there: no qk-norm, 1 norm group, full rope
# head dim, no attention gate, no MoVA, no shared experts. Attention is Llama attention
# with YaRN rope; the MLP is a softmax top-k router over SwiGLU experts.
#
# Load with:  mlx_lm.generate --model <repo> --trust-remote-code ...
# Apache-2.0, same as the base model.

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    vocab_size: int
    head_dim: int
    rope_theta: float
    max_position_embeddings: int
    num_experts: int = 0
    num_experts_per_tok: int = 1
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True
    num_shared_experts: int = 0
    router_score_func: str = "softmax"
    router_scaling_factor: float = 1.0
    moe_gate_bias: bool = False
    decoder_sparse_step: int = 1
    mlp_only_layers: List[int] = field(default_factory=list)
    rope_parameters: Optional[Dict[str, Any]] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    rope_head_dim: Optional[int] = None
    attention_bias: bool = False
    query_key_norm: bool = False
    layernorm_num_groups: int = 1
    attention_gate_func: Optional[str] = None
    mova_num_experts: int = 0
    tie_word_embeddings: bool = False

    def __post_init__(self):
        unsupported = []
        if self.query_key_norm:
            unsupported.append("query_key_norm")
        if self.layernorm_num_groups != 1:
            unsupported.append("layernorm_num_groups != 1")
        if self.attention_gate_func is not None:
            unsupported.append("attention_gate_func")
        if self.mova_num_experts:
            unsupported.append("MoVA")
        if self.num_shared_experts:
            unsupported.append("shared experts")
        if self.moe_gate_bias:
            unsupported.append("router bias")
        if self.router_score_func != "softmax":
            unsupported.append(f"router_score_func={self.router_score_func}")
        if self.rope_head_dim not in (None, self.head_dim):
            unsupported.append("partial rope")
        if unsupported:
            raise ValueError("k2_horizon_mlx.py does not support: " + ", ".join(unsupported))
        if self.rope_scaling is None and self.rope_parameters is not None:
            rp = dict(self.rope_parameters)
            if rp.get("rope_type", "default") != "default":
                assert rp["rope_type"] == "yarn", rp
                assert rp.get("truncate", True), "only truncate=True YaRN is implemented"
                # mlx YarnRoPE folds the HF attention_factor (0.1*ln(factor)+1) into its mscale.
                self.rope_scaling = {
                    "rope_type": "yarn",
                    "factor": rp["factor"],
                    "original_max_position_embeddings": rp["original_max_position_embeddings"],
                    "beta_fast": rp.get("beta_fast", 32.0),
                    "beta_slow": rp.get("beta_slow", 1.0),
                }
            if "rope_theta" in rp:
                self.rope_theta = rp["rope_theta"]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        bias = args.attention_bias
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=bias)
        self.rope = initialize_rope(
            self.head_dim,
            args.rope_theta,
            False,
            args.rope_scaling,
            args.max_position_embeddings,
        )

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoeBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.scaling = args.router_scaling_factor
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(args.hidden_size, args.moe_intermediate_size, args.num_experts)

    def __call__(self, x):
        probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k])
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        scores = (scores * self.scaling).astype(x.dtype)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, idx: int):
        super().__init__()
        self.self_attn = Attention(args)
        sparse = (
            args.num_experts > 0
            and idx not in args.mlp_only_layers
            and (idx + 1) % args.decoder_sparse_step == 0
        )
        self.mlp = SparseMoeBlock(args) if sparse else MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class K2HorizonModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = K2HorizonModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights):
        weights = {k: v for k, v in weights.items() if "rotary_emb.inv_freq" not in k}
        n = self.args.num_experts
        for l in range(self.args.num_hidden_layers):
            p = f"model.layers.{l}.mlp"
            for m in ("gate_proj", "up_proj", "down_proj"):
                if f"{p}.experts.0.{m}.weight" in weights:
                    weights[f"{p}.switch_mlp.{m}.weight"] = mx.stack(
                        [weights.pop(f"{p}.experts.{e}.{m}.weight") for e in range(n)]
                    )
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return weights

    @property
    def quant_predicate(self):
        # Keep the tiny router in full precision: quantizing it can flip top-1 choices.
        def predicate(path, module):
            if path.endswith("mlp.gate"):
                return False
            return True

        return predicate

    @property
    def layers(self):
        return self.model.layers
