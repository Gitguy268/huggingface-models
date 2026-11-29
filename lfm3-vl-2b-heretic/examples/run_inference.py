# SPDX-License-Identifier: Apache-2.0
"""Single-image inference recipe. Full model inference is not benchmarked by this script's publication."""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Downloaded model directory; for an adapter, its directory')
    parser.add_argument('--image', required=True)
    parser.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    parser.add_argument('--prompt', default='Convert this diagram into Mermaid code.')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    args = parser.parse_args()
    if not Path(args.image).is_file():
        parser.error('Input image does not exist')
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; install a matching PyTorch build or use --device cpu')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable; use --device cpu')
    model_dir = Path(args.model)
    adapter = (model_dir / 'adapter_config.json').exists()
    base = 'openbmb/MiniCPM-V-4.7-1B' if adapter else args.model
    revision = '286817f1132b998913a129a221c89b4402b4ab80' if adapter else None
    import json
    config = json.loads((model_dir / ('adapter_config.json' if adapter else 'config.json')).read_text())
    lfm = config.get('model_type') == 'lfm3_vl'
    processor = AutoProcessor.from_pretrained(base, revision=revision, trust_remote_code=lfm)
    dtype = torch.float32 if args.device == 'cpu' else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(base, revision=revision, dtype=dtype,
                trust_remote_code=lfm, attn_implementation='eager').to(args.device).eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.model).eval()
    messages = [{'role':'user','content':[{'type':'image','url':str(Path(args.image).resolve())},
                                        {'type':'text','text':args.prompt}]}]
    processing = {} if lfm else {'downsample_mode':'16x','max_slice_nums':1,'enable_thinking':False}
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                        return_dict=True, return_tensors='pt', **processing).to(args.device)
    # Preserve integer token/mask dtypes while matching floating image tensors to model precision.
    inputs = {k: v.to(dtype=dtype) if torch.is_tensor(v) and v.is_floating_point() else v for k,v in inputs.items()}
    options = {} if lfm else {'downsample_mode':'16x'}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, **options)
    print(processor.batch_decode(output[:,inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0])

if __name__ == '__main__':
    main()
