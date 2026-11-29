"""Stage 2: train the Ultravox projector (Whisper encoder + Kev-text frozen).

  python -m tk.train_audio --llm models/kev-text --out runs/proj [--resume] [--limit N --steps N]

Loss per answer token = CE(clean target) + kd * KL(teacher || student), where the teacher is the SAME frozen text
model reading the Whisper-turbo transcript as text (text-mode cleanup), and the student reads the audio. So the
text-mode cleaner is distilled into the audio path. Logits only at answer positions (tk/lm.py).
Checkpoints: <out>/last (resume), <out>/best (lowest valid CE); projector.safetensors uses release tensor names.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

from tk import paths
from tk.recovery import Recovery
from tk.lm import hidden, scored_logits
from tk.model import Projector, load_encoder, encode_audio
from tk.prompt import render, render_audio_parts, INSTRUCTIONS, IM_END
from tk.wer import read_jsonl

DEV = "mps"


class Batcher:
    def __init__(self, tok, emb, pad_id):
        self.tok, self.emb, self.pad_id = tok, emb, pad_id
        self.parts = {i: tuple(tok(p, add_special_tokens=False).input_ids for p in render_audio_parts(i))
                      for i in INSTRUCTIONS}

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def student(self, audio_embs, rows, instrs):
        """-> inputs_embeds (B,T,D), attention (B,T), labels (B,T)."""
        seqs, labs = [], []
        for a, r, ins in zip(audio_embs, rows, instrs):
            pre, post = self.parts[ins]
            tgt = self.ids(r["target"] + IM_END)
            dev = a.device
            e = torch.cat([self.emb(torch.tensor(pre, device=dev)), a.to(self.emb.weight.dtype),
                           self.emb(torch.tensor(post + tgt, device=dev))])
            lab = torch.full((e.shape[0],), -100, device=dev)
            lab[-len(tgt):] = torch.tensor(tgt, device=dev)
            seqs.append(e)
            labs.append(lab)
        return self._pad(seqs, labs)

    def teacher(self, rows):
        seqs, labs = [], []
        for r in rows:
            p, t = self.ids(render(r["input"])), self.ids(r["target"] + IM_END)
            ids = torch.tensor(p + t, device=DEV)
            lab = torch.full((len(ids),), -100, device=DEV)
            lab[-len(t):] = torch.tensor(t, device=DEV)
            seqs.append(self.emb(ids))
            labs.append(lab)
        return self._pad(seqs, labs)

    def _pad(self, seqs, labs):
        n = max(s.shape[0] for s in seqs)
        d = seqs[0].shape[1]
        E = torch.zeros(len(seqs), n, d, device=DEV, dtype=seqs[0].dtype)
        L = torch.full((len(seqs), n), -100, device=DEV)
        A = torch.zeros(len(seqs), n, device=DEV, dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            E[i, :len(s)], L[i, :len(l)], A[i, :len(s)] = s, l, 1
        return E, A, L


GAP = None


def load_wav(path):
    return sf.read(paths.AUDIO / path, dtype="float32")[0]


def load_wavs(rows):
    """A row with "audios" is a multi-window example: its clips joined with 0.4 s pauses."""
    import numpy as np
    out = []
    for r in rows:
        if "audios" in r:
            gap = np.zeros(6400, dtype=np.float32)
            out.append(np.concatenate([x for p in r["audios"] for x in (load_wav(p), gap)]))
        else:
            out.append(load_wav(r["audio"]))
    return out


def long_row(pool, rng) -> dict:
    """Join fluent clips until the audio passes 31 s (2+ llama.cpp windows), max 85 s."""
    parts, dur = [], 0.0
    while dur < 31.0:
        r = rng.choice(pool)
        if dur + r["dur"] + 0.4 > 85:
            continue
        parts.append(r)
        dur += r["dur"] + 0.4
    return {"id": "+".join(p["id"] for p in parts), "audios": [p["audio"] for p in parts],
            "input": " ".join(p["input"] for p in parts), "target": " ".join(p["target"] for p in parts)}


def audio_embs(enc, proj, wavs):
    return [proj(encode_audio(enc, w, DEV).float()) for w in wavs]


@torch.no_grad()
def valid_ce(llm, enc, proj, bt, rows, bs=4) -> float:
    proj.eval()
    tot = n = 0.0
    for i in range(0, len(rows), bs):
        rs = rows[i:i + bs]
        E, A, L = bt.student(audio_embs(enc, proj, load_wavs(rs)), rs, ["Transcribe."] * len(rs))
        lg, y = scored_logits(llm, hidden(llm, A, inputs_embeds=E), L)
        tot += F.cross_entropy(lg, y, reduction="sum").item()
        n += y.numel()
    proj.train()
    return tot / max(1, n)


@torch.no_grad()
def samples(llm, enc, proj, bt, rows, tok, max_new: int = 60) -> list[dict]:
    """Greedy decode a few fixed valid clips: shows early if the projector is ignored or the prompt is echoed."""
    proj.eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    out = []
    for r, w in zip(rows, load_wavs(rows)):
        pre, post = bt.parts["Transcribe."]
        E = bt.emb
        emb = torch.cat([E(torch.tensor(pre, device=DEV)), audio_embs(enc, proj, [w])[0].to(E.weight.dtype),
                         E(torch.tensor(post, device=DEV))])[None]
        g = llm.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=DEV),
                         max_new_tokens=max_new, do_sample=False, eos_token_id=end, pad_token_id=end)
        out.append({"id": r["id"], "out": tok.decode(g[0], skip_special_tokens=True).strip(), "target": r["target"]})
    proj.train()
    return out


def save_proj(proj, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    save_file({"multi_modal_projector." + k: v.detach().float().cpu().contiguous() for k, v in proj.state_dict().items()},
              path / "projector.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=str(paths.MODELS / "kev-text"))
    ap.add_argument("--train", default=str(paths.DATA / "audio-train.jsonl"))
    ap.add_argument("--valid", default=str(paths.DATA / "audio-valid.jsonl"))
    ap.add_argument("--out", default=str(paths.RUNS / "proj"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--long-frac", type=float, default=0.05, help="share of steps with multi-window examples")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.llm)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(a.llm, dtype=torch.bfloat16).to(DEV).eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    enc = load_encoder(paths.WHISPER, DEV)
    proj = Projector(d_text=llm.config.hidden_size).to(DEV).train()
    bt = Batcher(tok, llm.get_input_embeddings(), pad_id)
    tr = read_jsonl(a.train)[:a.limit]
    man = {}
    for s_ in ("fleurs-en-train", "vox-en-train", "ls-train"):
        man.update({r["id"]: r["dur"] for r in read_jsonl(paths.MANIFEST / f"{s_}.jsonl")})
    pool = [{**r, "dur": man[r["id"]]} for r in tr if r.get("part") == "B" and r["id"] in man]
    va = read_jsonl(a.valid)
    random.Random(0).shuffle(va)
    va = va[:a.n_valid]
    total = a.steps or int(len(tr) * a.epochs) // a.bs
    opt = torch.optim.AdamW(proj.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98))
    state = {"step": 0, "best": None, "log": []}
    recovery = Recovery("projector", a)
    if a.resume and not recovery.available() and (out / "last" / "state.json").exists():
        sd = load_file(out / "last" / "projector.safetensors")
        proj.load_state_dict({k[len("multi_modal_projector."):]: v for k, v in sd.items()})
        opt.load_state_dict(torch.load(out / "last" / "opt.pt"))
        state = json.loads((out / "last" / "state.json").read_text())

    rng = random.Random(a.seed + state["step"])
    if a.resume:
        state = recovery.restore(proj, opt, state, rng)
    start_step = state["step"]

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total - a.warmup)))))

    order = []
    for ep in range(math.ceil(total * a.bs / len(tr)) + 1):
        idx = list(range(len(tr)))
        random.Random(a.seed + ep).shuffle(idx)
        order += idx
    print(f"train {len(tr)} valid {len(va)} steps {total} bs {a.bs} kd {a.kd}", flush=True)
    if state["step"] == 0:
        state["log"].append({"step": 0, "valid_ce": valid_ce(llm, enc, proj, bt, va)})
        print(state["log"][-1], flush=True)
    t0, run_ce, run_kd = time.time(), 0.0, 0.0
    for step in range(state["step"], total):
        rows = [tr[i] for i in order[step * a.bs:(step + 1) * a.bs]]
        if pool and rng.random() < a.long_frac:
            rows = [long_row(pool, rng) for _ in range(max(1, a.bs // 2))]
        instrs = [rng.choice(INSTRUCTIONS) for _ in rows]
        wavs = load_wavs(rows)
        E, A, L = bt.student(audio_embs(enc, proj, wavs), rows, instrs)
        s_lg, y = scored_logits(llm, hidden(llm, A, inputs_embeds=E), L)
        loss_ce = F.cross_entropy(s_lg, y)
        loss = loss_ce
        if a.kd > 0:
            with torch.no_grad():
                TE, TA, TL = bt.teacher(rows)
                t_lg, ty = scored_logits(llm, hidden(llm, TA, inputs_embeds=TE), TL)
            assert torch.equal(ty, y)
            loss_kd = F.kl_div(F.log_softmax(s_lg, -1), F.log_softmax(t_lg, -1), log_target=True, reduction="batchmean")
            loss = loss + a.kd * loss_kd
            run_kd += loss_kd.item()
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        run_ce += loss_ce.item()
        s = step + 1
        if s % 25 == 0:
            el = time.time() - t0
            print(f"step {s}/{total} ce {run_ce / 25:.4f} kd {run_kd / 25:.4f} lr {lr_at(s):.2e} "
                  f"{el:.0f}s eta {el / (s - start_step) * (total - s) / 3600:.1f}h", flush=True)
            run_ce = run_kd = 0.0
        state["step"] = s
        evaluated = s % a.eval_every == 0 or s == total
        if evaluated:
            v = valid_ce(llm, enc, proj, bt, va)
            state["log"].append({"step": s, "valid_ce": v})
            print({"step": s, "valid_ce": v}, flush=True)
            for smp in samples(llm, enc, proj, bt, va[:6], tok):
                print(f"  [{smp['id']}]\n    out: {smp['out']}\n    tgt: {smp['target']}", flush=True)
            tmp = out / "last.tmp"
            save_proj(proj, tmp)
            torch.save(opt.state_dict(), tmp / "opt.pt")
            st = {**state, "step": s}
            if state["best"] is None or v < state["best"]:
                st["best"] = state["best"] = v
                shutil.rmtree(out / "best", ignore_errors=True)
                save_proj(proj, out / "best")
                (out / "best" / "state.json").write_text(json.dumps(st))
            (tmp / "state.json").write_text(json.dumps(st))
            shutil.rmtree(out / "last", ignore_errors=True)
            tmp.rename(out / "last")
        recovery.after_step(proj, opt, state, rng, evaluated=evaluated)
    (out / "train_log.json").write_text(json.dumps(state, indent=1))
    print("done best", state["best"], flush=True)


if __name__ == "__main__":
    sys.exit(main())
