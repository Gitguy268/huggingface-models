#!/usr/bin/env python3
"""Fleet-Clean, GGUF version: speech -> Fleet-2 transcript -> Laya word tagger -> clean text.

  python fleet_clean_gguf.py clip.wav                 # transcribe + clean (speech engine: see --asr)
  python fleet_clean_gguf.py --text "so, um, I I think we should go"   # clean text only
  python fleet_clean_gguf.py --json clip.wav           # raw + clean + per-word tags as JSON

Cleanup runs in llama.cpp: `llama-server` (on PATH or --llama-server) serves the tagger GGUF with per-token
embeddings, and this script applies the 768 -> 10 head from fleet-clean-tagger-head.gguf with numpy.
Needs: numpy, gguf (`pip install numpy gguf`), and a llama.cpp build with the modern-bert architecture.

Speech: by default Fleet-2 runs from whistle-fleet2-F16.gguf with the bundled whistle/whistle-cli (build it with
`sh whistle/build.sh`). --cact path/to/whistle.cact uses Cactus' native engine instead (pip install cactus-compute),
which is more accurate (see the model card).
"""
import argparse
import atexit
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# the word rule: fleet_clean_words.py ships next to this file (same file as fleet_clean/words.py in the project)
sys.path.insert(0, str(HERE))
from fleet_clean_words import C_KEEP, PUNCT_MODES, apply_tags, resolve, trailing_class  # noqa: E402


# ---- llama.cpp tagger ---------------------------------------------------------------------------------------
def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class GGUFTagger:
    def __init__(self, model, head, server=None, url=None, ctx=8192, gpu_layers=None):
        import numpy as np
        from gguf import GGUFReader
        r = GGUFReader(str(head))
        t = {x.name: np.array(x.data, dtype=np.float32) for x in r.tensors}
        n_out = int(r.fields["fleetclean-head.n_out"].contents())
        n_embd = int(r.fields["fleetclean-head.n_embd"].contents())
        self.w = t["head.weight"].reshape(n_out, n_embd)
        self.b = t["head.bias"].reshape(n_out)
        f = r.fields.get("fleetclean-head.delete_threshold")
        self.threshold = float(f.contents()) if f is not None else 0.5
        f = r.fields.get("fleetclean-head.punct_mode")
        self.punct_mode = str(f.contents()) if f is not None else "boundary"
        self.np = np
        self.proc = None
        if url:
            self.url = url.rstrip("/")
        else:
            exe = server or shutil.which("llama-server")
            if not exe:
                raise SystemExit("llama-server not found: install llama.cpp or pass --llama-server")
            port = _free_port()
            cmd = [exe, "-m", str(model), "--embeddings", "--pooling", "none", "--host", "127.0.0.1",
                   "--port", str(port), "-c", str(ctx), "-b", str(ctx), "-ub", str(ctx), "--log-disable"]
            if gpu_layers is not None:
                cmd += ["-ngl", str(gpu_layers)]
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            atexit.register(self.close)
            self.url = f"http://127.0.0.1:{port}"
            for _ in range(600):
                try:
                    if json.loads(self._get("/health")).get("status") == "ok":
                        break
                except Exception:
                    pass
                if self.proc.poll() is not None:
                    raise SystemExit("llama-server exited while loading the tagger")
                time.sleep(0.1)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=10)

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=5) as r:
            return r.read()

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def tokens(self, text):
        return self._post("/tokenize", {"content": text, "with_pieces": True, "add_special": True})["tokens"]

    def word_starts(self, words):
        """Token ids and, per word, the index of its first token. Tokens are mapped to words by their byte
        offsets in " " + text (byte-fallback pieces like <0xEC> count as one byte), so the rule never depends
        on how a word is split."""
        text = " ".join(words)
        toks = self.tokens(text)
        spans, pos = [], 0
        for w in words:
            start = len(text[:text.index(w, pos)].encode("utf-8"))
            spans.append((start, start + len(w.encode("utf-8"))))
            pos = text.index(w, pos) + len(w)
        first = [None] * len(words)
        offset = -1  # byte offset in text; the tokenizer adds one leading space
        wi = 0
        for ti, t in enumerate(toks):
            piece = t["piece"]
            if isinstance(piece, list):
                raw = bytes(piece)
            elif re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece):
                raw = bytes([int(piece[3:5], 16)])
            elif t["id"] in (1, 2) and piece in ("<bos>", "<eos>"):
                continue
            else:
                raw = piece.encode("utf-8")
            start = offset + (len(raw) - len(raw.lstrip(b" ")))
            while wi < len(words) and start >= spans[wi][1]:
                wi += 1
            if wi < len(words) and first[wi] is None and start >= spans[wi][0]:
                first[wi] = ti
            offset += len(raw)
        return [t["id"] for t in toks], first

    def embeddings(self, text):
        res = self._post("/embedding", {"content": text})
        return self.np.array(res[0]["embedding"], dtype=self.np.float32)

    def tag(self, words, delete_threshold=None):
        np = self.np
        delete_threshold = self.threshold if delete_threshold is None else delete_threshold
        if not words:
            return [], [], []
        ids, first = self.word_starts(words)
        emb = self.embeddings(" ".join(words))
        if len(emb) != len(ids):
            raise RuntimeError(f"{len(emb)} embeddings for {len(ids)} tokens")
        logits = emb @ self.w.T + self.b
        d, p, c = logits[:, :2], logits[:, 2:7], logits[:, 7:10]
        e = np.exp(d - d.max(-1, keepdims=True))
        p_del = (e / e.sum(-1, keepdims=True))[:, 1]
        out = ([], [], [])
        for w, t in zip(words, first):
            if t is None:
                vals = (0, trailing_class(w), C_KEEP)
            else:
                vals = (int(p_del[t] >= delete_threshold), int(p[t].argmax()), int(c[t].argmax()))
            for lst, v in zip(out, vals):
                lst.append(v)
        return out

    def clean(self, text, delete_threshold=None, punct_mode=None):
        words = text.split()
        d, p, c = self.tag(words, delete_threshold)
        P, C = resolve(words, d, p, c, punct_mode or self.punct_mode)
        return apply_tags(words, d, P, C), {"words": words, "delete": d, "punct": P, "case": C}


# ---- speech ----------------------------------------------------------------------------------------------------
def transcribe(wav, asr, whistle_gguf=None, whistle_cli=None, cact=None, language=None):
    if asr == "cactus":
        if not cact:
            raise SystemExit("--asr cactus needs --cact path/to/whistle.cact (Fleet-2's, from Lucasgitguy-co/Fleet-2)")
        import cactus
        res = cactus.transcribe(str(wav), language=language, weights=str(cact))
        return res["text"].strip(), res.get("language")
    cli = whistle_cli or _bundled_cli()
    if not cli:
        raise SystemExit("whistle-cli not found: run `sh whistle/build.sh` first (or pass --whistle-cli)")
    cmd = [cli, "-m", str(whistle_gguf), "-f", str(wav), "--json"]
    if language:
        cmd += ["-l", language]
    res = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    return res["text"].strip(), res.get("language")


def _bundled_cli():
    for c in (HERE / "whistle" / "whistle-cli", HERE / "whistle-cli"):
        if c.exists():
            return str(c)
    return shutil.which("whistle-cli")


def _find(patterns):
    for pat in patterns:
        hits = sorted(HERE.glob(pat))
        if hits:
            return hits[0]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="*", help="16 kHz mono WAV files")
    ap.add_argument("--text", help="clean this text instead of transcribing audio")
    ap.add_argument("--tagger", default=None, help="tagger GGUF (default: fleet-clean-tagger-Q8_0.gguf next to this file)")
    ap.add_argument("--head", default=None, help="head GGUF (default: fleet-clean-tagger-head.gguf)")
    ap.add_argument("--llama-server", default=None)
    ap.add_argument("--server-url", default=None, help="use a running llama-server instead of starting one")
    ap.add_argument("--asr", choices=["whistle-gguf", "cactus"], default=None)
    ap.add_argument("--whistle", default=None, help="whistle-fleet2-*.gguf")
    ap.add_argument("--whistle-cli", default=None)
    ap.add_argument("--cact", default=None, help="whistle.cact for --asr cactus")
    ap.add_argument("--language", default=None)
    ap.add_argument("--threshold", type=float, default=None, help="delete probability threshold (default: calibrated)")
    ap.add_argument("--punct", choices=PUNCT_MODES, default=None,
                    help="boundary (default): fix punctuation only where words were removed; full: re-punctuate everything")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not a.text and not a.audio:
        ap.error("give a WAV file or --text")
    tagger = GGUFTagger(a.tagger or _find(["fleet-clean-tagger-Q8_0.gguf", "fleet-clean-tagger-F16.gguf"]),
                        a.head or _find(["fleet-clean-tagger-head.gguf"]), a.llama_server, a.server_url)
    jobs = [("text", a.text)] if a.text else [("audio", p) for p in a.audio]
    asr = a.asr or ("cactus" if a.cact else "whistle-gguf")
    for kind, item in jobs:
        lang = a.language
        if kind == "audio":
            raw, lang = transcribe(item, asr, a.whistle or _find(["whistle-fleet2-F16.gguf", "whistle-fleet2-*.gguf"]),
                                   a.whistle_cli, a.cact, a.language)
        else:
            raw = item
        clean, tags = tagger.clean(raw, a.threshold, a.punct)
        if a.json:
            print(json.dumps({"source": str(item) if kind == "audio" else None, "language": lang, "raw": raw,
                              "clean": clean, **tags}, ensure_ascii=False))
        else:
            print(clean)
    tagger.close()


if __name__ == "__main__":
    main()
