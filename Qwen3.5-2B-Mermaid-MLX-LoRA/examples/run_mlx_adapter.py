# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--adapter',required=True)
    p.add_argument('--image',required=True)
    p.add_argument('--prompt',default='Convert this diagram into Mermaid code.')
    a=p.parse_args()
    if not Path(a.image).is_file(): p.error('Input image does not exist')
    from huggingface_hub import snapshot_download
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    from mlx_vlm.trainer import prepare_model_for_training
    base=snapshot_download('mlx-community/Qwen3.5-2B-4bit',revision='674aaa7240b91e8012fcad5d791b7dfe5ba90207')
    model,processor=load(base)
    model=prepare_model_for_training(model,checkpoint_path=Path(a.adapter)/'adapters.safetensors')
    model.eval()
    prompt=apply_chat_template(processor,load_config(base),a.prompt,num_images=1)
    result=generate(model,processor,prompt,image=[a.image],max_tokens=256,verbose=False)
    print(result.text)

if __name__=='__main__': main()
