from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AUDIO = DATA / "audio"        # <set>/<id>.flac, 16 kHz mono
MANIFEST = DATA / "manifest"  # <set>.jsonl: id, set, lang, dur, ref, extras
TEACHER = DATA / "teacher"    # <set>.jsonl: id, hyp (whisper-large-v3-turbo GGUF via whisper.cpp)
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
MODELS = ROOT / "models"

HF_USER = "Lucasgitguy-co"
WHISPER = MODELS / "whisper-large-v3-turbo"
QWEN = MODELS / "Qwen3.5-0.8B-Base"
KEV = MODELS / "kev-0.8b"
