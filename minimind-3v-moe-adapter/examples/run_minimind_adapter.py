# SPDX-License-Identifier: Apache-2.0
"""Apply the adapter using the publisher-confirmed MiniMind-V implementation.

The documented upstream MoE checkpoint is a compatibility candidate; the original
training base revision was not recorded in the adapter configuration.
"""
import argparse
from pathlib import Path
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,help='Clone of jingyaogong/minimind-v')
    p.add_argument('--base',required=True,help='Downloaded compatible MiniMind-3V MoE base')
    p.add_argument('--vision',required=True,help='Downloaded siglip2-base-p32-256-ve')
    p.add_argument('--adapter',required=True)
    p.add_argument('--image',required=True)
    p.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu')
    p.add_argument('--prompt',default='Describe the objects and relationships in this image.')
    a=p.parse_args()
    if not Path(a.image).is_file(): p.error('Input image not found')
    sys.path.insert(0,str(Path(a.source).resolve()))
    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    from peft import PeftModel
    from model.model_vlm import MiniMindVLM
    base=MiniMindVLM.from_pretrained(a.base,vision_model_path='',dtype=torch.float32)
    if not base.config.use_moe: p.error('This adapter requires the MoE base, not the dense MiniMind model')
    base.vision_encoder,processor=MiniMindVLM.get_vision_model(a.vision)
    if base.vision_encoder is None or processor is None:
        p.error('The separate SigLIP vision encoder could not be loaded')
    model=PeftModel.from_pretrained(base,a.adapter).eval().to(a.device)
    tokenizer=AutoTokenizer.from_pretrained(a.base)
    with Image.open(a.image) as image:
        pixels={k:v.to(a.device) for k,v in MiniMindVLM.image2tensor(image.convert('RGB'),processor).items()}
    content=base.config.image_special_token*base.config.image_token_len+'\n'+a.prompt
    text=tokenizer.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,open_thinking=False)
    inputs=tokenizer(text,return_tensors='pt').to(a.device)
    with torch.inference_mode():
        result=model.generate(input_ids=inputs['input_ids'],attention_mask=inputs['attention_mask'],pixel_values=pixels,
                              max_new_tokens=256,do_sample=False,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(result[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True))

if __name__=='__main__': main()
