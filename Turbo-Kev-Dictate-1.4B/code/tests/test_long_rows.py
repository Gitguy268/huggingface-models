"""Multi-window training rows: joined audio passes 31 s, gives 2+ llama.cpp windows, targets joined in order."""
import random

from tk import paths
from tk.model import log_mel_windows
from tk.train_audio import long_row, load_wavs
from tk.wer import read_jsonl


def test_long_row():
    man = {r["id"]: r["dur"] for r in read_jsonl(paths.MANIFEST / "dis-train.jsonl")}
    rows = [r for r in read_jsonl(paths.DATA / "audio-train.jsonl") if r["set"] == "dis-train"][:50]
    pool = [{**r, "dur": man[r["id"]]} for r in rows]
    rng = random.Random(0)
    for _ in range(5):
        r = long_row(pool, rng)
        w = load_wavs([r])[0]
        assert 31.0 <= len(w) / 16000 <= 85.5
        assert log_mel_windows(w).shape[0] == int((len(w) / 160 + 3001) // 3000) >= 2
        assert r["target"].startswith(pool[[p["id"] for p in pool].index(r["id"].split("+")[0])]["target"])


if __name__ == "__main__":
    test_long_row()
    print("ok")
