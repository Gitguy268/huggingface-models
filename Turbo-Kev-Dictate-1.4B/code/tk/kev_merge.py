"""Merge the Kev-0.8B LoRA into Qwen3.5-0.8B-Base -> models/kev-merged (same layout as the base repo).

W += (lora_alpha / r) * B @ A for every adapted weight (plain LoRA; same rule as llama.cpp conversion/lev.py).
Kev's pointer head (head.pt) is a classifier and is not part of a text model, so it is not used.
"""
from __future__ import annotations

import json
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tk import paths

OUT = paths.MODELS / "kev-merged"


def main() -> None:
    cfg = json.loads((paths.KEV / "adapter_config.json").read_text())
    assert cfg["peft_type"] == "LORA" and cfg.get("bias", "none") == "none" and not cfg.get("use_dora")
    assert not cfg.get("use_rslora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
    scale = cfg["lora_alpha"] / cfg["r"]
    lora: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(paths.KEV / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            base, _, part = k[k.index("layers."):].partition(".lora_")
            lora.setdefault("model.language_model." + base + ".weight", {})[part[0]] = f.get_tensor(k).float()
    src = paths.QWEN / "model.safetensors-00001-of-00001.safetensors"
    out = {}
    merged = 0
    with safe_open(src, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in lora:
                ab = lora[k]
                delta = scale * (ab["B"] @ ab["A"])
                assert delta.shape == t.shape, (k, delta.shape, t.shape)
                t = (t.float() + delta).to(t.dtype)
                merged += 1
            out[k] = t.contiguous()
    assert merged == len(lora), (merged, len(lora))
    OUT.mkdir(parents=True, exist_ok=True)
    for p in paths.QWEN.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and not p.name.startswith("._"):
            shutil.copy2(p, OUT / p.name)
    save_file(out, OUT / src.name, metadata=meta)
    print(f"merged {merged} LoRA weights (scale {scale}) -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
