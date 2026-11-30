"""Teacher agreement of the Spot Snake d1-2B ONNX graph, read with the checkpoint's own
host code (runner.SlotReader + api.SystemOneApi), plus reference rows for the game's
JavaScript port. The engine follows the pattern of liquidonnx.d1.session (Liquid4All/onnx-export).
  python d1_eval.py CKPT_DIR GRAPH DATA_DIR FIXTURES [LIMIT]
SPDX-License-Identifier: MIT"""
import importlib, json, sys, types
from pathlib import Path
import numpy as np, onnxruntime as ort, torch
from transformers import AutoTokenizer

ckpt, graph, data, fixtures = map(Path, sys.argv[1:5])
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 0
sys.dont_write_bytecode = True
pkg = types.ModuleType("d1host"); pkg.__path__ = [str(ckpt.resolve())]; sys.modules["d1host"] = pkg
host = types.SimpleNamespace(**{n: importlib.import_module(f"d1host.{n}") for n in ("api", "calibration", "lfm3", "prompt", "runner")})
runner = host.runner

class Engine(runner.SlotReader, host.api.SystemOneApi):
    run = runner.SystemOne.run
    _readouts = runner.SystemOne._readouts
    def __init__(self):
        raw = json.loads((ckpt / "config.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        bos = getattr(self.tokenizer, "bos_token", None); self.bos = bos if isinstance(bos, str) else ""
        self.lead = host.prompt.default_lead(raw["model_type"], self.tokenizer)
        self.calibration = host.calibration.Calibration.load(ckpt / "calibration.json")
        self.state_style, self.system, self.option_style = host.prompt.DEFAULT_STATE_STYLE, host.prompt.DEFAULT_SYSTEM, "desc"
        self._serve(types.SimpleNamespace(**raw), set_size=None)
        self.processor, self.revision = None, None
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.session = ort.InferenceSession(str(graph), so, providers=["CPUExecutionProvider"])
        self.last = None
    def _batches(self, seqs): return [[j] for j in range(len(seqs))]
    def _slot_logits(self, seqs, batch, slots, pointer):
        [b] = batch
        _, _, ids, _, question, _, _ = seqs[b]
        n, positions = len(ids), [s[3] for s in slots]
        feed = {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, n), np.int64),
                "position_ids": np.arange(n, dtype=np.int64)[None], "question_ids": np.array([question], np.int64),
                "slot_positions": np.array(positions, np.int64),
                "image_features": np.zeros((0, 2048), np.float32), "video_features": np.zeros((0, 2048), np.float32)}
        self.last = {"ids": list(ids), "question_ids": list(question), "slot_positions": positions}
        codes = torch.from_numpy(self.session.run(["logits"], feed)[0])
        return codes - torch.logsumexp(codes, dim=-1, keepdim=True), None

eng = Engine()
reload = json.loads((ckpt / "reload-check.json").read_text())["predictions"]
rows = [json.loads(l) for l in open(data / "test.jsonl")]
rows = rows[:limit] if limit else rows
good = same = seen = 0; golden = []
for r in rows:
    criteria = dict(zip(r["moves"], r["options"]))
    q = {"move": {"type": "choice", "instructions": r["ask"], "criteria": criteria}}
    out = eng.system_one(r["state"], q)
    move = out["answers"]["move"]["choice"]
    good += move in r["winners"]
    if r["id"] in reload: seen += 1; same += move == reload[r["id"]]
    if len(golden) < 20:
        q2 = host.prompt.Choice(r["ask"], criteria) if hasattr(host.prompt, "Choice") else None
        golden.append({"state": r["state"], "ask": r["ask"], "moves": r["moves"], "options": r["options"], **eng.last,
                       "readout": host.prompt.readout_ids(eng.tokenizer, q2), "move": move})
report = {"graph": graph.name, "provider": "CPUExecutionProvider", "rows": len(rows), "teacher_agreement": good / len(rows),
          "same_move_as_safetensors": {"rows": seen, "agreement": same / max(1, seen)}}
print(report)
fixtures.write_text(json.dumps({"rows": golden}) + "\n")
if not limit: (graph.parent / ".." / "onnx-check.json").resolve().write_text(json.dumps(report, indent=2) + "\n")
