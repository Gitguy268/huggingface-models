# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,help='Path to one epoch folder, e.g. model/ep3')
    p.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu')
    p.add_argument('--prompt',default='Write Mermaid code for a flowchart: Start, Process, End.')
    a=p.parse_args()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    dtype=torch.float32 if a.device=='cpu' else torch.float16
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=dtype,attn_implementation='eager').to(a.device).eval()
    text=tokenizer.apply_chat_template([{'role':'user','content':a.prompt}],tokenize=False,add_generation_prompt=True)
    inputs=tokenizer(text,return_tensors='pt').to(a.device)
    with torch.inference_mode():
        result=model.generate(**inputs,max_new_tokens=256,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(result[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True))

if __name__=='__main__': main()
