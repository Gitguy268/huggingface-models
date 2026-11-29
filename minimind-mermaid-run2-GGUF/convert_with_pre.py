"""Run llama.cpp's convert_hf_to_gguf.py, but map an unrecognised BPE pre-tokenizer hash to a known name.
usage: PRE_HASH=<chkhsh> PRE_NAME=gpt-2 python convert_with_pre.py <normal convert_hf_to_gguf args>
Only use this after checking the tokenizer's pre_tokenizer really is that one; verify with llama-tokenize after."""
import os, sys, runpy
L = os.environ.get("LLAMA_CPP", os.path.expanduser("~/.cache/spot-snake/llama.cpp"))
sys.path.insert(0, L); sys.path.insert(0, L + "/gguf-py")
from conversion import base
orig = base.TextModel.get_vocab_base_pre
def patched(self, tokenizer):
    try:
        return orig(self, tokenizer)
    except NotImplementedError:
        print(f"convert_with_pre: using pre-tokenizer {os.environ['PRE_NAME']!r}")
        return os.environ["PRE_NAME"]
base.TextModel.get_vocab_base_pre = patched
sys.argv[0] = L + "/convert_hf_to_gguf.py"
runpy.run_path(sys.argv[0], run_name="__main__")
