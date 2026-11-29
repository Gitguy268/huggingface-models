"""Compare receipt JSON quality with separate runs for each model."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.trainer import prepare_model_for_training

BASE = "xiaomi-research/Xiaomi-OCR-0"


def leaves(value, prefix=""):
    if isinstance(value, dict):
        return set().union(*(leaves(v, f"{prefix}/{k}") for k, v in value.items()))
    if isinstance(value, list):
        return set().union(*(leaves(v, f"{prefix}/{i}") for i, v in enumerate(value)))
    return {(prefix, json.dumps(value, ensure_ascii=False))}


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter")
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.adapter and args.quantized:
        parser.error("Adapter metadata restores its own quantization; omit --quantized.")
    model, processor = load(BASE)
    if args.adapter:
        model = prepare_model_for_training(model, checkpoint_path=args.adapter)
    elif args.quantized:
        # A newly attached LoRA adapter initially has a zero update.
        model = prepare_model_for_training(model, quantization_bits=4)
    model.eval()
    root = Path("data").resolve()
    rows = [json.loads(line) for line in (root / f"{args.split}.jsonl").read_text().splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No evaluation examples")
    valid = exact = matched = predicted = expected = 0
    predictions = []
    for index, row in enumerate(rows):
        prompt = apply_chat_template(processor, model.config, row["messages"][0]["content"], num_images=1)
        result = generate(model, processor, prompt,
                          image=[str(root / row["images"][0])],
                          max_tokens=1536, temperature=0.0, verbose=False)
        target = json.loads(row["messages"][1]["content"])
        gold = leaves(target)
        try:
            obj = parse_json(result.text)
            valid += 1
            exact += int(obj == target)
            pred = leaves(obj)
        except (ValueError, TypeError):
            pred = set()
        matched += len(pred & gold)
        predicted += len(pred)
        expected += len(gold)
        predictions.append({"image": row["images"][0], "target": target, "prediction": result.text})
        print(f"{index + 1}/{len(rows)} JSON valid={valid}, exact={exact}", flush=True)
        mx.clear_cache()
    metrics = {
        "base_model": BASE, "adapter": args.adapter,
        "baseline_quantized": args.quantized,
        "split": args.split, "examples": len(rows),
        "valid_json_rate": valid / len(rows),
        "exact_json_match": exact / len(rows),
        "leaf_micro_f1": 2 * matched / max(1, predicted + expected),
        "note": "Exact path/value metric; menu array order matters. Resized, length-filtered CORD subset, not an official benchmark score."
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2))
    destination.with_suffix(".predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
