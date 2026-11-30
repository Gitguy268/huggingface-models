"""Check every downloaded LFS file against the sha256 the Hub reports (data/manifest.json)."""
import json, sys
from huggingface_hub import HfApi
m = json.load(open("data/manifest.json"))
api = HfApi()
where = {"work/base-hf": ("Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic", "model"),
         "data/raw/voidreaper": ("Voidreaper2026/cybersec-master-dataset", "dataset"),
         "data/raw/vyber07": ("Vyber07/cyber-security", "dataset"),
         "data/raw/eval/CyberMetric": ("tihanyin/CyberMetric", "dataset"),
         "data/raw/eval/ARC": ("allenai/ai2_arc", "dataset")}
bad = checked = 0
for path, info in m["files"].items():
    for pre, (repo, kind) in where.items():
        if path.startswith(pre):
            break
    else:
        continue
    rel = path[len(pre.rsplit("/", 1)[0]) + 1:] if pre.startswith("data/raw/eval") else path[len(pre) + 1:]
    rel = rel.split("/", 1)[1] if pre.startswith("data/raw/eval/ARC") else rel
    rel = rel.replace("CyberMetric/", "") if "CyberMetric" in pre else rel
    meta = api.get_paths_info(repo, [rel], repo_type=kind, revision=m["revisions"][repo])
    lfs = meta[0].lfs if meta else None
    if lfs is None:
        continue
    checked += 1
    ok = lfs.sha256 == info["sha256"] and lfs.size == info["bytes"]
    bad += not ok
    print("OK " if ok else "BAD", path)
print(f"{checked} LFS files checked, {bad} bad")
sys.exit(1 if bad or not checked else 0)
