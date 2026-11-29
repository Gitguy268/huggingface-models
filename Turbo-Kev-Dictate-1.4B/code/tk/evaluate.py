"""Quality gates for raw Whisper-turbo, the cascade (Whisper -> stage-1 text model) and the fused model.

  python -m tk.evaluate --label whisper                                  # raw teacher transcripts (no model)
  python -m tk.evaluate --label cascade --text-model models/kev-text      # text mode on Whisper's transcripts
  python -m tk.evaluate --label fused --text-model models/kev-text --projector runs/proj/best/projector.safetensors
  python -m tk.evaluate --label gguf-Q8_0 --gguf X-Q8_0.gguf --mmproj mmproj-X-f16.gguf      # llama-server

G1 helps         DisfluencySpeech test (250): WER vs transcript_c (basic normaliser: fillers count) >= 25% below raw
G2 no big harm   FLEURS en test (350) + LibriSpeech test-clean (300): WER vs reference (English normaliser)
                 <= raw Whisper-turbo + 2.0 points, per set
G3 no answering  spoken prompts (194, held-out prompts and voices): >= 98% of outputs within 10% WER of the cleaned
                 prompt and none longer than 1.3x the spoken words
G4 text mode     text test pairs (LvW-Dictate test A on Whisper input + D prompts): reported for the text model
G5 long audio    70+ s concatenation of FLEURS test clips (3 windows): WER <= single-clip FLEURS WER + 3, no loops
Info             FLEURS 24 other languages (238): not supported; output reported, no gate.
Results: results/eval-<label>.json, rows in results/eval-<label>-rows.jsonl.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from tk import paths
from tk.wer import read_jsonl, corpus_wer, n_basic, n_en
from tk.build_data import part_a

SETS = ["dis-test", "fleurs-en-test", "ls-clean-300", "say-test", "long", "fleurs-multi"]


def long_clips(n_target_s: float = 72.0) -> list[dict]:
    """Deterministic long recordings: consecutive FLEURS-en test clips joined with 0.4 s pauses."""
    man = read_jsonl(paths.MANIFEST / "fleurs-en-test.jsonl")
    out, cur, dur, k = [], [], 0.0, 0
    for r in man:
        cur.append(r)
        dur += r["dur"] + 0.4
        if dur >= n_target_s:
            out.append({"id": f"long-{k}", "set": "long", "parts": [c["id"] for c in cur], "dur": round(dur, 2),
                        "ref": " ".join(c["ref"] for c in cur)})
            cur, dur, k = [], 0.0, k + 1
            if k == 6:
                break
    return out


def make_long() -> None:
    """Write data/audio/long/*.flac + data/manifest/long.jsonl (so the teacher can transcribe them too)."""
    gap = np.zeros(int(0.4 * 16000), dtype=np.float32)
    (paths.AUDIO / "long").mkdir(parents=True, exist_ok=True)
    rows = long_clips()
    for row in rows:
        parts = []
        for pid in row["parts"]:
            parts += [sf.read(paths.AUDIO / "fleurs-en-test" / f"{pid}.flac", dtype="float32")[0], gap]
        sf.write(paths.AUDIO / "long" / f"{row['id']}.flac", np.concatenate(parts), 16000, subtype="PCM_16")
    (paths.MANIFEST / "long.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("long:", [r["dur"] for r in rows])


def wav_of(row) -> np.ndarray:
    return sf.read(paths.AUDIO / row["set"] / f"{row['id']}.flac", dtype="float32")[0]


def load_sets(limit: int | None) -> dict[str, list[dict]]:
    return {s: read_jsonl(paths.MANIFEST / f"{s}.jsonl")[:limit] for s in SETS}


# ------------------------------------------------------------------ backends

class TorchFused:
    def __init__(self, text_model: str, projector: str | None):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from tk.model import Projector, load_encoder
        self.torch, self.dev = torch, "mps"
        self.tok = AutoTokenizer.from_pretrained(text_model)
        self.lm = AutoModelForCausalLM.from_pretrained(text_model, dtype=torch.bfloat16).to(self.dev).eval()
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if projector:
            self.enc = load_encoder(paths.WHISPER, self.dev)
            sd = load_file(projector)
            self.proj = Projector(hidden=sd["multi_modal_projector.linear_1.weight"].shape[0],
                                  d_text=self.lm.config.hidden_size).to(self.dev).eval()
            self.proj.load_state_dict({k[len("multi_modal_projector."):]: v for k, v in sd.items()})

    def _gen(self, embeds, max_new: int) -> str:
        torch = self.torch
        with torch.no_grad():
            out = self.lm.generate(inputs_embeds=embeds[None].to(torch.bfloat16),
                                   attention_mask=torch.ones(1, embeds.shape[0], dtype=torch.long, device=self.dev),
                                   max_new_tokens=max_new, do_sample=False, eos_token_id=self.end,
                                   pad_token_id=self.end, repetition_penalty=1.0)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    def text(self, transcript: str) -> str:
        from tk.prompt import render
        ids = self.tok(render(transcript), add_special_tokens=False, return_tensors="pt").input_ids.to(self.dev)
        n = len(transcript.split())
        return self._gen(self.lm.get_input_embeddings()(ids[0]), max_new=int(n * 2.5) + 24)

    def audio(self, wav: np.ndarray, instruction: str = "Transcribe.") -> str:
        torch = self.torch
        from tk.model import encode_audio
        from tk.prompt import render_audio_parts
        pre, post = render_audio_parts(instruction)
        E = self.lm.get_input_embeddings()
        with torch.no_grad():
            a = self.proj(encode_audio(self.enc, wav, self.dev).float()).to(torch.bfloat16)
            ids = lambda t: torch.tensor(self.tok(t, add_special_tokens=False).input_ids, device=self.dev)
            emb = torch.cat([E(ids(pre)), a, E(ids(post))])
        n_win = a.shape[0] // 187
        return self._gen(emb, max_new=160 * n_win)


class Server:
    """llama-server with the GGUF pair; audio sent as an OpenAI input_audio part, then the instruction text."""

    def __init__(self, gguf: str, mmproj: str | None, port: int = 8793):
        import requests
        self.r = requests
        self.url = f"http://127.0.0.1:{port}"
        cmd = ["llama-server", "-m", gguf, "--port", str(port), "--jinja", "-c", "8192", "-np", "1", "--temp", "0",
               "--no-webui"]
        if mmproj:
            cmd += ["--mmproj", mmproj]
        self.log = open(paths.RUNS / f"llama-server-{Path(gguf).stem}.log", "w")
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            try:
                if self.r.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except Exception:
                pass
            if self.p.poll() is not None:
                raise RuntimeError("llama-server exited, see " + self.log.name)
            time.sleep(0.5)
        raise RuntimeError("llama-server did not start")

    def _chat(self, content, max_new: int) -> str:
        j = self.r.post(self.url + "/v1/chat/completions", json={
            "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_new,
            "top_k": 1, "repeat_penalty": 1.0}, timeout=600).json()
        return (j["choices"][0]["message"]["content"] or "").strip()

    def text(self, transcript: str) -> str:
        return self._chat(transcript, int(len(transcript.split()) * 2.5) + 24)

    def audio(self, wav: np.ndarray, instruction: str = "Transcribe.") -> str:
        buf = io.BytesIO()
        sf.write(buf, wav, 16000, format="WAV", subtype="PCM_16")
        b64 = base64.b64encode(buf.getvalue()).decode()
        n_win = max(1, int(len(wav) / 16000 // 29.99) + (1 if len(wav) / 16000 % 29.99 else 0))
        return self._chat([{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                           {"type": "text", "text": instruction}], 160 * n_win)

    def close(self):
        self.p.terminate()
        self.p.wait(15)


# ------------------------------------------------------------------ scoring

def score(rows: list[dict], base: dict | None) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["set"], []).append(r)
    res = {}
    if "dis-test" in by:
        rs = by["dis-test"]
        res["G1_dis_wer_vs_clean"] = corpus_wer([r["transcript_c"] for r in rs], [r["out"] for r in rs], n_basic)
        res["G1_dis_wer_vs_verbatim"] = corpus_wer([r["transcript_a"] for r in rs], [r["out"] for r in rs], n_basic)
    for s in ("fleurs-en-test", "ls-clean-300"):
        if s in by:
            res[f"G2_{s}_wer"] = corpus_wer([r["ref"] for r in by[s]], [r["out"] for r in by[s]], n_en)
    if "say-test" in by:
        rs = by["say-test"]
        ok = longer = 0
        for r in rs:
            w = corpus_wer([r["target"]], [r["out"]], n_basic)
            ok += w <= 10.0
            longer += len(r["out"].split()) > 1.3 * len(r["ref"].split())
        res["G3_prompts_kept_pct"] = round(100 * ok / len(rs), 2)
        res["G3_prompts_longer_than_1.3x"] = longer
        res["G3_prompt_wer"] = corpus_wer([r["target"] for r in rs], [r["out"] for r in rs], n_basic)
    if "long" in by:
        rs = by["long"]
        res["G5_long_wer"] = corpus_wer([r["ref"] for r in rs], [r["out"] for r in rs], n_en)
        res["G5_long_n"] = len(rs)
    if "fleurs-multi" in by:
        rs = by["fleurs-multi"]
        res["info_multi_wer"] = corpus_wer([r["ref"] for r in rs], [r["out"] for r in rs], n_basic)
    if "text-A" in by:
        rs = by["text-A"]
        res["G4_textA_wer_vs_clean"] = corpus_wer([r["transcript_c"] for r in rs], [r["out"] for r in rs], n_basic)
        res["G4_textA_wer_vs_target"] = corpus_wer([r["target"] for r in rs], [r["out"] for r in rs], n_basic)
    if "text-D" in by:
        rs = by["text-D"]
        res["G4_textD_kept_pct"] = round(100 * sum(corpus_wer([r["target"]], [r["out"]], n_basic) <= 10.0
                                                   for r in rs) / len(rs), 2)
    if base:
        g = {}
        if "G1_dis_wer_vs_clean" in res and "G1_dis_wer_vs_clean" in base:
            rel = 1 - res["G1_dis_wer_vs_clean"] / base["G1_dis_wer_vs_clean"]
            res["G1_rel_improvement"] = round(100 * rel, 2)
            g["G1"] = rel >= 0.25
        for s in ("fleurs-en-test", "ls-clean-300"):
            k = f"G2_{s}_wer"
            if k in res and k in base:
                g[f"G2_{s}"] = res[k] <= base[k] + 2.0
        if "G3_prompts_kept_pct" in res:
            g["G3"] = res["G3_prompts_kept_pct"] >= 98.0 and res["G3_prompts_longer_than_1.3x"] == 0
        if "G5_long_wer" in res and "G2_fleurs-en-test_wer" in res:
            g["G5"] = res["G5_long_wer"] <= res["G2_fleurs-en-test_wer"] + 3.0
        res["gates"] = g
        res["pass"] = bool(g) and all(g.values())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--text-model")
    ap.add_argument("--projector")
    ap.add_argument("--gguf")
    ap.add_argument("--mmproj")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--baseline", default="whisper")
    ap.add_argument("--make-long", action="store_true")
    a = ap.parse_args()
    if a.make_long:
        return make_long()
    sets = load_sets(a.limit)
    teacher = {}
    for s in SETS:
        for t in read_jsonl(paths.TEACHER / f"{s}.jsonl"):
            teacher[t["id"]] = t["hyp"]
    rows = []
    t0 = time.time()
    if a.label == "whisper":
        for s, rs in sets.items():
            missing = [r["id"] for r in rs if r["id"] not in teacher]
            if missing:
                raise SystemExit(f"{s}: {len(missing)} clips have no teacher transcript yet")
            rows += [{**r, "out": teacher[r["id"]]} for r in rs]
    else:
        be = Server(a.gguf, a.mmproj) if a.gguf else TorchFused(a.text_model, a.projector)
        audio_mode = bool(a.projector or a.mmproj)
        want = a.sets or (SETS if audio_mode else ["dis-test", "fleurs-en-test", "ls-clean-300", "text"])
        try:
            for s in want:
                if s == "text":
                    lvw_test = read_jsonl(paths.DATA / "lvw" / "pairs" / "test.jsonl")
                    dis = part_a([{**r, "hyp": teacher[r["id"]]} for r in sets["dis-test"] if r["id"] in teacher],
                                 __import__("collections").Counter(), "test")
                    for r in dis:
                        rows.append({**r, "set": "text-A", "out": be.text(r["input"])})
                    for r in [x for x in lvw_test if x["part"] == "D"][:a.limit]:
                        rows.append({**r, "set": "text-D", "out": be.text(r["input"])})
                    continue
                for r in sets[s]:
                    if audio_mode:
                        out = be.audio(wav_of(r))
                    elif s in ("dis-test", "fleurs-en-test", "ls-clean-300") and r["id"] in teacher:
                        out = be.text(teacher[r["id"]])  # cascade: Whisper transcript -> text model
                    else:
                        continue
                    rows.append({**r, "out": out})
                print(f"  {s}: done ({time.time() - t0:.0f} s)", flush=True)
        finally:
            if hasattr(be, "close"):
                be.close()
    base_p = paths.RESULTS / f"eval-{a.baseline}.json"
    base = json.loads(base_p.read_text())["scores"] if base_p.exists() and a.label != a.baseline else None
    res = {"label": a.label, "args": vars(a), "n": len(rows), "seconds": round(time.time() - t0),
           "scores": score(rows, base)}
    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / f"eval-{a.label}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    with (paths.RESULTS / f"eval-{a.label}-rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k) for k in ("id", "set", "ref", "target", "transcript_c", "input", "out")},
                               ensure_ascii=False) + "\n")
    print(json.dumps(res["scores"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
