"""Prepare CORD receipt-to-JSON examples, keeping official splits separate."""
import json
from pathlib import Path

import mlx.core as mx
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from mlx_vlm.models.qwen3_5 import Qwen3VLProcessor
from mlx_vlm.trainer.datasets.next_token import VisionDataset

BASE = "xiaomi-research/Xiaomi-OCR-0"
PROMPT = (
    "Extract this receipt as JSON using the CORD schema: menu, sub_total, total. "
    "Use CORD field names such as nm, cnt, price, subtotal_price, tax_price, "
    "and total_price. Preserve printed values as strings, omit absent fields, "
    "and return only JSON."
)


def main():
    root = Path("data").resolve()
    root.mkdir(exist_ok=True)
    # Use the same native processor registered by MLX-VLM's model loader.
    # Transformers' generic loader unnecessarily requires Torch/Torchvision here.
    processor = Qwen3VLProcessor.from_pretrained(BASE)
    config = json.loads(Path(hf_hub_download(BASE, "config.json")).read_text())
    preparer = VisionDataset([], config, processor, train_on_completions=True)
    summary = {}
    for split in ("train", "validation", "test"):
        folder = root / "images" / split
        folder.mkdir(parents=True, exist_ok=True)
        kept = skipped = 0
        rows = load_dataset("naver-clova-ix/cord-v2", split=split, streaming=True)
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for index, source in enumerate(rows):
                target = json.loads(source["ground_truth"])["gt_parse"]
                answer = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
                image = source["image"].convert("RGB")
                image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                path = folder / f"{index:04d}.png"
                row = {
                    "images": [image],
                    "messages": [
                        {"role": "user", "content": PROMPT},
                        {"role": "assistant", "content": answer},
                    ],
                }
                prepared = preparer.process(row)
                length = prepared["input_ids"].shape[-1]
                supervised = int(mx.sum(prepared["completion_mask"]).item())
                # Reject entire examples rather than silently truncating the JSON.
                if length > 1536 or supervised == 0:
                    skipped += 1
                    continue
                image.save(path)
                row["images"] = [str(path.relative_to(root))]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                if (index + 1) % 50 == 0:
                    print(f"{split}: examined {index + 1}, retained {kept}", flush=True)
                del prepared
                mx.clear_cache()
        if not kept:
            raise RuntimeError(f"No usable examples in {split}")
        summary[split] = {"retained": kept, "excluded_for_length_or_mask": skipped}
        print(split, summary[split], flush=True)
    (root / "preparation.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
