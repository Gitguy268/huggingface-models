"""Shared helpers: model loading and per-domain prompt sets."""
import random

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Expert order used everywhere: index e in the MoE == DOMAINS[e].
EXPERTS = ["main", "rl_code2", "rl_if", "rl_stem"]
DOMAINS = ["general", "code_math", "instruct", "stem"]


def load(path, dtype=torch.bfloat16, device=DEVICE):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    # Load straight onto the device: .to() after a CPU load briefly doubles memory.
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, trust_remote_code=True, device_map=device
    ).eval()
    return tok, model


def chat(tok, prompt, effort="high"):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
        reasoning_effort=effort,
    )


def _take(ds, col, n, seed):
    rows = [r[col] for r in ds]
    random.Random(seed).shuffle(rows)
    return [r.strip() for r in rows if r and r.strip()][:n]


def domain_prompts(n, offset=0, seed=0):
    """n prompts per domain; offset lets calibration and held-out sets not overlap."""
    m = n + offset
    general = _take(load_dataset("mlabonne/harmless_alpaca", split="train"), "text", m, seed)
    mbpp = _take(load_dataset("google-research-datasets/mbpp", "full", split="train"), "text", m, seed)
    gsm = _take(load_dataset("openai/gsm8k", "main", split="train"), "question", m, seed)
    ifeval = _take(load_dataset("google/IFEval", split="train"), "prompt", m, seed)
    sciq = _take(load_dataset("allenai/sciq", split="train"), "question", m, seed)
    half = n // 2
    code_math = mbpp[offset // 2: offset // 2 + half] + gsm[offset // 2: offset // 2 + (n - half)]
    return {
        "general": general[offset:offset + n],
        "code_math": code_math,
        "instruct": ifeval[offset:offset + n],
        "stem": sciq[offset:offset + n],
    }
