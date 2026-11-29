"""Upload release folders to Hugging Face (Lucasgitguy-co). Run after export + cards.
  python scripts/publish_hf.py [--check]"""
import os, sys
from huggingface_hub import HfApi
api = HfApi()
OWNER = "Lucasgitguy-co"
repos = [
    ("model", f"{OWNER}/K2-Horizon-0.9B-System1", "out/hf", "release/README.md"),
    ("model", f"{OWNER}/K2-Horizon-0.9B-System1-MLX-4bit", "out/mlx-4bit", "release/README-mlx-4bit.md"),
    ("model", f"{OWNER}/K2-Horizon-0.9B-System1-MLX-8bit", "out/mlx-8bit", "release/README-mlx-8bit.md"),
    ("model", f"{OWNER}/K2-Horizon-0.9B-System1-GGUF", "out/gguf", "release/README-gguf.md"),
    ("dataset", f"{OWNER}/k2-horizon-system1-distill", "release/dataset", "release/README-dataset.md"),
]
check = "--check" in sys.argv
for kind, rid, folder, card in repos:
    if not os.path.isdir(folder) or not any(f.endswith((".safetensors", ".gguf", ".jsonl")) for f in os.listdir(folder)):
        print("skip (empty)", rid); continue
    assert os.path.exists(card), card
    print(("would upload" if check else "upload"), rid, "<-", folder)
    if check:
        continue
    api.create_repo(rid, repo_type=kind, exist_ok=True)
    api.upload_folder(repo_id=rid, repo_type=kind, folder_path=folder, commit_message="K2-Horizon-0.9B-System1 release")
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=rid, repo_type=kind)
    if kind == "model" and rid.endswith("System1"):
        api.upload_folder(repo_id=rid, folder_path="release/pipeline", path_in_repo="pipeline")
