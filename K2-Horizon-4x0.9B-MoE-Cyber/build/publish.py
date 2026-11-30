"""Upload everything to huggingface.co/Lucasgitguy-co (public), then check it from the Hub.

  python scripts/publish.py            # upload all 4 model repos + the Space, link from the base card
  python scripts/publish.py --verify   # download from the Hub and run each format once
Uploads are resumable (upload_large_folder): if one stops, run the same command again.
"""
import json, os, subprocess, sys

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ORG = "Lucasgitguy-co"
NAME = "K2-Horizon-4x0.9B-MoE-Cyber"
BASE = f"{ORG}/K2-Horizon-4x0.9B-MoE-heretic"
REPOS = [("out/hf", f"{ORG}/{NAME}"), ("out/mlx-8bit", f"{ORG}/{NAME}-MLX-8bit"),
         ("out/mlx-4bit", f"{ORG}/{NAME}-MLX-4bit"), ("out/gguf", f"{ORG}/{NAME}-GGUF")]
SPACE = f"{ORG}/K2-Horizon-Cyber-Chat"
IGNORE = ["._*", "**/._*", ".DS_Store", "**/.DS_Store", ".cache/**", "**/.cache/**"]
api = HfApi()


def publish():
    assert api.whoami()["name"] == ORG, "log in as Lucasgitguy-co first: ~/.venvs/k2-cyber/bin/hf auth login"
    for folder, repo in REPOS:
        assert os.path.exists(f"{folder}/README.md"), f"{folder}/README.md missing: run scripts/write_cards.py"
    subprocess.run(["dot_clean", "-m", "out"], check=False)
    subprocess.run(["dot_clean", "-m", "web"], check=False)
    for folder, repo in REPOS:
        print(f"== {repo}  <-  {folder}", flush=True)
        api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=folder, repo_type="model", ignore_patterns=IGNORE,
                          commit_message=f"Upload {repo.split('/')[1]}")
    print(f"== Space {SPACE}", flush=True)
    api.create_repo(SPACE, repo_type="space", space_sdk="static", private=False, exist_ok=True)
    api.upload_folder(repo_id=SPACE, folder_path="web", repo_type="space", ignore_patterns=IGNORE,
                      commit_message="K2-Horizon Cyber Chat (wllama, runs in the browser)")
    link_from_base()
    print("\nPUBLISHED:")
    for _, repo in REPOS:
        print(f"  https://huggingface.co/{repo}")
    print(f"  https://huggingface.co/spaces/{SPACE}")


def link_from_base():
    """Add one line to the base model's card pointing at the fine-tune (idempotent)."""
    p = hf_hub_download(BASE, "README.md")
    text = open(p).read()
    line = (f"| Fine-tuned | [{NAME}](https://huggingface.co/{ORG}/{NAME}): cybersecurity version "
            f"(normal, MLX, GGUF, [browser](https://huggingface.co/spaces/{SPACE})) |")
    if NAME in text:
        print("base card already links to the fine-tune"); return
    anchor = "| Uncensoring |"
    if anchor not in text:
        print("WARN: base card layout changed; not editing it"); return
    i = text.index(anchor)
    j = text.index("\n", i)
    text = text[:j + 1] + line + "\n" + text[j + 1:]
    api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=BASE,
                    commit_message=f"Link the {NAME} fine-tune")
    print("linked from", BASE)


def verify():
    py = sys.executable
    print("== transformers config + tokenizer from the Hub")
    subprocess.run([py, "-c", f"""
from transformers import AutoConfig, AutoTokenizer
c = AutoConfig.from_pretrained('{ORG}/{NAME}', trust_remote_code=True); t = AutoTokenizer.from_pretrained('{ORG}/{NAME}')
print(c.model_type, c.num_experts, len(t))"""], check=True)
    print("== MLX 4-bit from the Hub")
    subprocess.run([py, "-m", "mlx_lm", "generate", "--model", f"{ORG}/{NAME}-MLX-4bit", "--trust-remote-code",
                    "--max-tokens", "80", "--prompt", "What is a firewall? One sentence."], check=True)
    print("== GGUF Q4_K_M from the Hub")
    p = hf_hub_download(f"{ORG}/{NAME}-GGUF", f"{NAME}-Q4_K_M.gguf")
    prompt = ("<|begin_of_text|><|ifm|im_start|>user\nWhat is a firewall? One sentence.<|ifm|im_end|>"
              "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n")
    subprocess.run(["llama-completion", "-m", p, "-p", prompt, "-n", "60", "--temp", "0", "-no-cnv"], check=True)
    print("== Space files")
    files = api.list_repo_files(SPACE, repo_type="space")
    assert {"index.html", "app.js", "models.json", "vendor/wllama/wllama.wasm"} <= set(files), files
    print("Space OK:", f"https://huggingface.co/spaces/{SPACE}  (open it in a browser and load a model)")
    print("VERIFY_DONE")


if __name__ == "__main__":
    verify() if "--verify" in sys.argv else publish()
