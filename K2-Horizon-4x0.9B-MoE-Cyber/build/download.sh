#!/bin/bash
# Download the pinned base model, the two training datasets (JSON only) and the eval sets.
# Resumable: rerun to finish an interrupted download. Writes data/manifest.json.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=~/.venvs/k2-cyber/bin/hf
BASE_REV=9df56e4e2c0a1a3ec3163d00902d5d1e0dae600a
VOID_REV=ab9722491852c72fad81badaa7651561f1361e48
VYB_REV=bc7a780571cb67d482250649ab573908b9557873
CM_REV=32759c2fa90274706219e1cf946cadff93da52e3
ARC_REV=210d026faf9955653af8916fad021475a3f00453

echo "== base model (6.1 GB)"
$HF download Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic --revision $BASE_REV \
  --local-dir work/base-hf --exclude "build/*"
echo "== Voidreaper2026/cybersec-master-dataset (2.7 GB, one JSONL)"
$HF download Voidreaper2026/cybersec-master-dataset cybersec_master.jsonl --repo-type dataset \
  --revision $VOID_REV --local-dir data/raw/voidreaper
echo "== Vyber07/cyber-security (only the 2 instruction JSONL files, 0.6 GB)"
$HF download Vyber07/cyber-security CyberSec-Dataset_escaped.jsonl 220426-CyberSec-Dataset_escaped.jsonl \
  --repo-type dataset --revision $VYB_REV --local-dir data/raw/vyber07
echo "== eval sets: CyberMetric-500, ARC-Easy test"
$HF download tihanyin/CyberMetric CyberMetric-500-v1.json --repo-type dataset --revision $CM_REV --local-dir data/raw/eval
$HF download allenai/ai2_arc ARC-Easy/test-00000-of-00001.parquet --repo-type dataset --revision $ARC_REV --local-dir data/raw/eval

echo "== sha256"
~/.venvs/k2-cyber/bin/python - <<PY
import hashlib, json, pathlib
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
files = sorted(p for d in ["work/base-hf", "data/raw"] for p in pathlib.Path(d).rglob("*")
               if p.is_file() and "/.cache/" not in str(p) and not p.name.startswith("._"))
m = {"revisions": {"Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic": "$BASE_REV",
                   "Voidreaper2026/cybersec-master-dataset": "$VOID_REV",
                   "Vyber07/cyber-security": "$VYB_REV",
                   "tihanyin/CyberMetric": "$CM_REV", "allenai/ai2_arc": "$ARC_REV"},
     "files": {str(p): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files}}
json.dump(m, open("data/manifest.json", "w"), indent=1)
print(len(files), "files hashed -> data/manifest.json")
PY
echo DOWNLOAD_DONE
