#!/usr/bin/env python3
"""LvW-Dictate: speech -> Phonon-2.5 transcript -> cleaned text (English), in one command.

  pip install "fermion-research[mlx]" mlx-lm          # Apple silicon
  pip install fermion-research torch transformers     # Linux / Windows (CPU)
  python dictate.py recording.wav [more.wav ...] [--raw] [--json]

Step 1, Phonon-2.5 (FermionResearch, CC-BY-4.0, 25 languages), runs through the fermion-research engine.
Step 2, the cleanup model (Lucasgitguy-co/LvW-Dictate-1.5B, Apache-2.0), only for English: removes fillers, repeats,
false starts and self-corrections, fixes punctuation. Other languages are returned exactly as Phonon wrote them.
A guard returns the raw transcript whenever the cleanup would shorten it below 40% or lengthen it past 110%.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MODEL = "Lucasgitguy-co/LvW-Dictate-1.5B"

# ----------------------------------------------------------------- shared with dictate_gguf.py (kept identical)
SYSTEM = ("Clean up this dictated transcript: remove filler words, repeats, false starts and self-corrections, and fix "
          "punctuation and capitalisation. Keep the speaker's words and meaning. Never add, answer, translate or "
          "summarise anything. Output only the cleaned transcript.")
BOS, START, END = "<|begin_of_text|>", "<|ifm|im_start|>", "<|ifm|im_end|>"
NO_THINK = "<ifm|think>\n</ifm|think>\n"
CHUNK_WORDS = 120
MIN_RATIO, MAX_RATIO = 0.40, 1.10
EN_WORDS = frozenset("""
the and of that it you for are with this they have but not what all were we when your can there an which she how
their if would about been has had them could i i'm it's don't my just our from or by one more some like into
then than these those other because very also any who where why does did doesn't didn't can't won't isn't wasn't
i've i'll i'd you're we're they're that's there's let's yeah yes okay well really think know mean going get got
should shall must might much many such only even over after before through between under while again still most
make made said say people time year way thing things something anything nothing everything good new first last
""".split())
EN_WEAK = frozenset("is was in he to on a at his her as so do be will no its him us me up out off".split())
FOREIGN = frozenset("""
de het een en van niet ook maar dat zijn wordt und der  das ist nicht ein eine mit sich auch le la les et est des
du une pas que qui dans pour sur el los las y del por una con para es il di che della per non sono och att är det
som för inte av ja je na se ne że nie jest się oraz ale jak o pa ki da ta te ti mi si sa su kao ili nu și cu
în pe mai sau og ikke af til  ei ole että sekä  oli és az egy hogy nem van vagy yra kad bet ar arba
un ir ka tas uz kā
""".split())
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
_NON_LATIN = re.compile("[^\u0000-ɏ‘-‟…]")
EN_THRESHOLD = 0.12
_EDGE = re.compile(r"^[^\w']+|[^\w']+$")


def render(transcript: str) -> str:
    return f"{BOS}{START}system\n{SYSTEM}{END}{START}user\n{transcript}{END}{START}assistant\n{NO_THINK}"


def is_english(text: str) -> bool:
    if _NON_LATIN.search(text):
        return False
    # English "I" is always upper case; a lower-case "i" is Polish/Danish/Croatian
    words = [w.lower() for w in _WORD.findall(text.replace("’", "'")) if w != "i"]
    if not words:
        return False
    en = sum(1.0 if w in EN_WORDS else 0.5 if w in EN_WEAK else 0.0 for w in words) / len(words)
    fo = sum(w in FOREIGN or not w.isascii() for w in words) / len(words)
    return en - 2 * fo >= EN_THRESHOLD


def chunks(text: str, n: int = CHUNK_WORDS) -> list[str]:
    sents = re.split(r"(?<=[.?!])\s+", text.strip())
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > n:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return [c for c in out if c.strip()]


def n_words(text: str) -> int:
    return sum(1 for w in text.split() if _EDGE.sub("", w.lower()))


def guard(raw: str, cleaned: str) -> tuple[str, bool]:
    cleaned = cleaned.split(END)[0].strip()
    nr, nc = n_words(raw), n_words(cleaned)
    if not cleaned or nr == 0 or nc < MIN_RATIO * nr or nc > MAX_RATIO * nr + 1:
        return raw, True
    return cleaned, False


def clean_transcript(text: str, generate) -> dict:
    """generate(prompt_string, max_new_tokens) -> completion text. Returns {text, english, fallback_chunks}."""
    if not text.strip() or not is_english(text):
        return {"text": text, "english": False, "fallback_chunks": 0}
    parts, fb = [], 0
    for c in chunks(text):
        fixed, _ = repair(c, generate(render(c), min(768, 3 * len(c.split()) + 24)).split(END)[0].strip())
        out, used = guard(c, fixed)
        parts.append(out)
        fb += used
    return {"text": " ".join(parts), "english": True, "fallback_chunks": fb}
# deletion check (same as lvw_dictate/repair.py)
_SENT_END = re.compile(r"[.?!]+$")
HARD_FILLERS = {"uh", "um", "er", "erm", "ah", "eh", "hmm", "mm", "uhm", "mhm"}
SOFT = {"uh", "um", "er", "erm", "ah", "eh", "hmm", "mm", "uhm", "mhm"}   # "Oh, Bartley" keeps its "Oh"
# fillers only when written with a comma ("like,", "Well,") or opening a sentence ("So I went"):
# "He well knew", "so angry", "like music" keep them
COMMA_SOFT = {"like", "just", "basically", "see", "anyway", "now", "well", "so", "okay", "ok", "yeah"}
PHRASES = [("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of"), ("you", "see"), ("i", "guess"),
           ("let's", "see"), ("let", "me", "see")]
STOP = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at", "for", "with", "is", "are", "was", "were",
        "be", "it", "this", "that", "i", "you", "we", "they", "he", "she", "my", "your", "our", "do", "does", "did",
        "have", "has", "had", "will", "would", "can", "could", "if", "so", "as", "by", "from", "not", "no", "there"}
CORRECTION = {"no", "sorry", "wait", "rather", "meant", "mean", "actually", "scratch", "correction"}


def _norm(w: str) -> str:
    return _EDGE.sub("", w.lower()).replace("’", "'")


def _lcs_pairs(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """LCS that keeps the LATER copy of repeated words (in a restart the later words are the correction)."""
    n, m = len(a), len(b)
    ra, rb = a[::-1], b[::-1]
    return [(n - 1 - i, m - 1 - j) for i, j in reversed(_lcs_left(ra, rb))]


def _lcs_left(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _only_fillers(span: list[str]) -> bool:
    k = 0
    while k < len(span):
        for ph in PHRASES:
            if tuple(span[k:k + len(ph)]) == ph:
                k += len(ph)
                break
        else:
            if span[k] not in SOFT:
                return False
            k += 1
    return True


def _strip_fillers(span: list[str]) -> list[str]:
    out, k = [], 0
    while k < len(span):
        for ph in PHRASES:
            if tuple(span[k:k + len(ph)]) == ph:
                k += len(ph)
                break
        else:
            if span[k] not in SOFT:
                out.append(span[k])
            k += 1
    return out


def span_ok(span: list[str], after: list[str], before: list[str] = (), tokens: list[str] = (),
            starts: list[bool] = ()) -> bool:
    """span: deleted normalised words; after/before: the normalised input words around it; tokens/starts: the
    span's original tokens (with punctuation) and whether each opens a sentence."""
    tokens = tokens or span
    starts = starts or [False] * len(span)
    mapped = [("uh" if w in COMMA_SOFT and (t.endswith(",") or st) else w)
              for w, t, st in zip(span, tokens, starts)]
    if _only_fillers(mapped):
        return True
    core = _strip_fillers(mapped)                             # "like, the" -> "the": then check for a repeat
    if not core:
        return True
    if list(after[:len(core)]) == core or list(before[-len(core):]) == core:
        return True                                           # exact repeat: "I I", "to to", "we should, we should"
    content = [w for w in core if w not in STOP]
    if len(content) == 1:          # one word: only a near repeat counts ("deliberate where, deliberate cold"),
        window = set(before[-2:]) | set(after[:3])   # or a comma-marked false start of a word said soon after
        if tokens and tokens[-1].endswith(",") and content[0] in set(before[-12:]) | set(after[:12]):
            return True
    else:
        window = set(before[-(len(span) + 6):]) | set(after[:len(span) + 6])
    if content and sum(w in window for w in content) >= max(1, 0.5 * len(content)):
        return True                                           # restart: "the Librem 14 does, Librem 14, running"
    if not content and after and core[0] == after[0]:
        return True                                           # "we want, we need": restart of function words
    if not content and tokens[-1].endswith(",") and core[-1] in set(before[-3:]) | set(after[:3]):
        return True                                           # "any there, free ... out there"
    wrong = [w for w in core if w not in CORRECTION]          # "Tuesday, no, sorry," -> the replaced item
    if len(span) <= 8 and any(w in CORRECTION for w in span[1:]) and 1 <= len(wrong) <= 4:
        return True                                           # self-correction
    return False


def capitalise(text: str) -> str:
    def up(m):
        return m.group(1) + m.group(2).upper()
    text = re.sub(r"^(\W*)(\w)", up, text)
    return re.sub(r"([.?!]\s+\W*)(\w)", up, text)


def rebuild(tokens: list[str], keep: list[bool]) -> str:
    out: list[str] = []
    pending = None
    for t, k in zip(tokens, keep):
        if not k:
            m = _SENT_END.search(t)
            if m and out:
                pending = m.group(0)
            continue
        if pending and out and not _SENT_END.search(out[-1]):
            out[-1] = out[-1].rstrip(",;:") + pending
        pending = None
        out.append(t)
    if out and pending and not _SENT_END.search(out[-1]):
        out[-1] = out[-1].rstrip(",;:") + pending
    if out and not _SENT_END.search(out[-1]):
        out[-1] = out[-1].rstrip(",;:")
        if tokens and _SENT_END.search(tokens[-1]):
            out[-1] += _SENT_END.search(tokens[-1]).group(0)
    return capitalise(re.sub(r"^[,;:\s]+", "", " ".join(out)))


def drop_hard_fillers(text: str) -> str:
    toks = text.split()
    keep = [_norm(t) not in HARD_FILLERS for t in toks]
    return text if all(keep) else rebuild(toks, keep)


def repair(raw: str, cleaned: str) -> tuple[str, int]:
    """Return (text, number of restored spans); -1 when the output changed words and the raw text was used.
    Two alignments are tried (keep the later / the earlier copy of repeated words); if either explains every
    deletion, the model's output stands."""
    first = _repair(raw, cleaned, _lcs_pairs)
    if first[1] <= 0:
        return first
    second = _repair(raw, cleaned, _lcs_left)
    return second if second[1] == 0 else first


def _repair(raw: str, cleaned: str, align) -> tuple[str, int]:
    toks = raw.split()
    idx = [i for i, t in enumerate(toks) if _norm(t)]
    a = [_norm(toks[i]) for i in idx]
    b = [_norm(t) for t in cleaned.split() if _norm(t)]
    pairs = align(a, b)
    if len(pairs) < len(b):                                   # the model added or changed words
        return drop_hard_fillers(raw), -1
    kept = {i for i, _ in pairs}
    keep_w = [k in kept for k in range(len(a))]
    restored = 0
    k = 0
    while k < len(a):
        if keep_w[k]:
            k += 1
            continue
        e = k
        while e < len(a) and not keep_w[e]:
            e += 1
        starts = [idx[q] == 0 or bool(_SENT_END.search(toks[idx[q] - 1])) for q in range(k, e)]
        if not span_ok(a[k:e], a[e:], a[:k], [toks[idx[q]] for q in range(k, e)], starts):
            for q in range(k, e):
                keep_w[q] = True
            restored += 1
        k = e
    if restored == 0:
        return drop_hard_fillers(cleaned), 0
    keep = [False] * len(toks)
    for k, i in enumerate(idx):
        keep[i] = keep_w[k] and a[k] not in HARD_FILLERS
    return rebuild(toks, keep), restored
# ----------------------------------------------------------------- end of shared part


def transcribe(paths: list[str]) -> list[str]:
    from fermion._speech import backends, fetch
    from fermion.transcribe import _resolve
    repo, key, pin, _ = _resolve("phonon-2.5")
    kind = backends.resolve("dictate")
    model = backends.load(kind, fetch.ensure(repo, key, pin), profile=key, backend=pin["backend"], quiet=True)
    return [model.transcribe_detailed(p).triple()[0].strip() for p in paths]


def mlx_generator(src: Path):
    """mlx-lm loads K2-Horizon as Llama (same tensor names; only config.json differs): build that view once."""
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    view = Path.home() / ".cache" / "lvw-dictate" / f"mlx-{src.name}"
    if not (view / "config.json").exists():
        view.mkdir(parents=True, exist_ok=True)
        c = json.loads((src / "config.json").read_text())
        rp = c["rope_parameters"]
        cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": c["hidden_size"],
               "intermediate_size": c["intermediate_size"], "num_hidden_layers": c["num_hidden_layers"],
               "num_attention_heads": c["num_attention_heads"], "num_key_value_heads": c["num_key_value_heads"],
               "head_dim": c["head_dim"], "rms_norm_eps": c["rms_norm_eps"], "vocab_size": c["vocab_size"],
               "max_position_embeddings": c["max_position_embeddings"], "rope_theta": c["rope_theta"],
               "rope_scaling": {"type": "yarn", "rope_type": "yarn", "factor": rp["factor"],
                                "original_max_position_embeddings": rp["original_max_position_embeddings"],
                                "beta_fast": rp["beta_fast"], "beta_slow": rp["beta_slow"]},
               "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False, "bos_token_id": 0,
               "eos_token_id": [1, 64019], "pad_token_id": c["pad_token_id"], "torch_dtype": "bfloat16"}
        (view / "config.json").write_text(json.dumps(cfg, indent=2))
        for f in src.iterdir():
            if f.name != "config.json" and (f.suffix in (".json", ".safetensors", ".jinja")):
                (view / f.name).unlink(missing_ok=True)
                (view / f.name).symlink_to(f.resolve())
    model, tok = load(str(view))
    greedy = make_sampler(temp=0.0)

    def gen(prompt: str, n: int) -> str:
        ids = tok.encode(prompt, add_special_tokens=False)
        return generate(model, tok, ids, max_tokens=n, sampler=greedy, verbose=False)
    return gen


def torch_generator(src: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(src, trust_remote_code=True, dtype=torch.bfloat16).eval()

    def gen(prompt: str, n: int) -> str:
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=n, do_sample=False, eos_token_id=[1, 64019], pad_token_id=64255)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
    return gen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--model", default=MODEL, help="Hub id or local folder of the cleanup model")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    ap.add_argument("--raw", action="store_true", help="also print Phonon's raw transcript")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    raws = transcribe(a.audio)
    src = Path(a.model)
    if not src.is_dir():
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.model, revision=a.revision))
    gen = None
    if any(t.strip() and is_english(t) for t in raws):
        backend = a.backend
        if backend == "auto":
            backend = "mlx" if sys.platform == "darwin" and __import__("platform").machine() == "arm64" else "torch"
        gen = mlx_generator(src) if backend == "mlx" else torch_generator(src)
    for path, raw in zip(a.audio, raws):
        res = clean_transcript(raw, gen) if gen else {"text": raw, "english": False, "fallback_chunks": 0}
        if a.json:
            print(json.dumps({"file": path, "raw": raw, **res}, ensure_ascii=False))
        else:
            if a.raw:
                print(f"raw:   {raw}")
            print(res["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
