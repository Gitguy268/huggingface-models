"""Teacher agreement of the exported Laya graph on Spot Snake decision rows, plus
reference token ids for the game's JavaScript sequence builder. SPDX-License-Identifier: MIT"""
import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
from transformers import AutoTokenizer
from laya.common import build_sequence

ckpt, graph, data, fixtures = map(Path, sys.argv[1:5])
cfg = json.loads((ckpt / "rl_agent_config.json").read_text())
tok = AutoTokenizer.from_pretrained(str(ckpt / "tokenizer"))
sess = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
report, golden = {}, []
for name in ("test.jsonl", "challenge_test.jsonl"):
    rows = [json.loads(l) for l in open(data / name, encoding="utf-8")]
    good = {}
    for r in rows:
        q = r["questions"]["move"]
        iq = {"t": "choice", "ins": q["instructions"], "crit": q["criteria"]}
        ids, markers = build_sequence(tok, r["state"], iq, max_len=cfg["max_len"], head_max_len=cfg["head_max_len"])
        k = len(markers)
        z = sess.run(["logits"], {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, len(ids)), np.int64),
                                   "marker_pos": np.array([markers], np.int64), "marker_mask": np.ones((1, k), bool),
                                   "qtype": np.array([0], np.int64)})[0][0]
        move = list(q["criteria"])[int(np.argmax(z[:k]))]
        g = good.setdefault(r["language"], [0, 0]); g[0] += move in r["winners"]; g[1] += 1
        if name == "test.jsonl" and len(golden) < 20:
            golden.append({"state": r["state"], "ask": q["instructions"], "moves": list(q["criteria"]),
                           "options": ["%s: %s" % kv for kv in q["criteria"].items()], "ids": ids, "markers": markers, "move": move})
    report[name] = {lang: {"agreement": a / n, "rows": n} for lang, (a, n) in good.items()}
    print(name, report[name], flush=True)
fixtures.write_text(json.dumps({"special": {"cls": tok.cls_token_id, "sep": tok.sep_token_id, "mask": tok.mask_token_id},
                                "max_len": cfg["max_len"], "head_max_len": cfg["head_max_len"], "rows": golden}) + "\n")
(graph.parent.parent / "onnx-check.json").write_text(json.dumps({"graph": graph.name, "provider": "CPUExecutionProvider", "teacher_agreement": report}, indent=2) + "\n")
