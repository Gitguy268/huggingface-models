"""Train the K2-Horizon cyber LoRA on Modal (one GPU) as far as a dollar budget allows.

  ~/.venvs/k2-modal/bin/python -m modal run scripts/modal_train.py --budget-usd 1.7 --local-rows 6000

- Same data, batch order, LoRA, loss and AdamW/LR schedule as scripts/train.py (see torch_lora.py),
  so the checkpoint continues in MLX on the Mac with `./run.sh train` (exact resume incl. optimizer).
- First measures its own speed (forward+backward, no update), then fixes the total number of rows:
  what fits in the Modal budget + --local-rows for the Mac. Written to plan.json and never changed.
- Saves every 200 micro-batches and right before the time budget ends, then stops.
- The local entrypoint uploads data/sft once and downloads the checkpoint into work/adapters/.
"""
import json, os, time

import modal

APP = "k2-cyber-train"
GPU = "L40S"
USD_PER_HOUR = 1.95 + 0.25          # L40S + CPU/memory (rounded up)
BASE = "Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic"
BASE_REV = "9df56e4e2c0a1a3ec3163d00902d5d1e0dae600a"
HERE = os.path.dirname(os.path.abspath(__file__))

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.15.0", "transformers==5.22.2", "safetensors==0.8.0", "numpy==2.5.4",
                      "huggingface-hub==2.4.0", "tokenizers==0.23.3", "jinja2==3.1.6")
         .add_local_file(os.path.join(HERE, "torch_lora.py"), "/root/torch_lora.py"))
vol = modal.Volume.from_name("k2-cyber-train", create_if_missing=True)
app = modal.App(APP, image=image)

CFG = dict(rank=16, scale=2.0, dropout=0.05, lr=1e-4, lr_end=1e-6, batch=2, accum=8, max_seq=2048,
           seed=0, save_every=200)


@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=3600, retries=0)
def train(budget_s: float, local_rows: int):
    import sys
    sys.path.insert(0, "/root")
    import numpy as np, torch
    from huggingface_hub import snapshot_download
    from safetensors.numpy import save_file, load_file
    from transformers import AutoModelForCausalLM
    import torch_lora as L

    t_start = time.time()
    deadline = t_start + budget_s - 150          # keep time for the last save
    c = CFG
    ck = "/vol/ckpt"
    os.makedirs(ck, exist_ok=True)
    rows_all = [json.loads(l) for l in open("/vol/data/train.jsonl")]
    lens_all = [len(r["tokens"]) for r in rows_all]

    path = snapshot_download(BASE, revision=BASE_REV, cache_dir="/vol/hf",
                             allow_patterns=["*.json", "*.py", "*.safetensors", "*.jinja"])
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(c["seed"])
    L.add_lora(model, c["rank"], c["scale"], c["dropout"])
    model.train()
    params = [p for _, mods, _ in L.lora_params(model) for m in mods for p in (m.A, m.B)]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.2f}M; model loaded in {time.time() - t_start:.0f}s", flush=True)

    def make_batch(idx, rows):
        toks = [rows[j]["tokens"][:c["max_seq"]] for j in idx]
        Lmax = min(1 + 32 * ((max(map(len, toks)) + 31) // 32), c["max_seq"])
        arr = np.zeros((len(idx), Lmax), np.int64)
        for r, t in enumerate(toks):
            arr[r, :len(t)] = t
        return (torch.from_numpy(arr).cuda(), torch.tensor([rows[j]["offset"] for j in idx]).cuda(),
                torch.tensor([len(t) for t in toks]).cuda(), sum(map(len, toks)))

    # ---- plan: measure speed once, fix the total rows ----
    plan_p = f"{ck}/plan.json"
    if os.path.exists(plan_p):
        plan = json.load(open(plan_p))
    else:
        probe_b, _ = L.batch_order(lens_all, c["batch"], c["accum"], c["seed"])
        tok, t0 = 0, None
        for i, b in enumerate(probe_b[:14]):
            if i == 4:
                torch.cuda.synchronize(); t0 = time.time(); tok = 0
            ids, off, ln, n = make_batch(b, rows_all)
            loss, _ = L.masked_loss(model, ids, off, ln)
            (loss / c["accum"]).backward()
            tok += n
        torch.cuda.synchronize()
        tps = tok / (time.time() - t0)
        for p in params:
            p.grad = None
        left = deadline - time.time()
        mean_tok = float(np.mean(lens_all))
        modal_rows = int(tps * left * 0.93 / mean_tok)
        rows = min(len(rows_all), modal_rows + local_rows)
        rows -= rows % (c["batch"] * c["accum"])
        plan = {"rows": rows, "modal_tokens_per_s": round(tps, 1), "modal_rows_est": modal_rows,
                "local_rows": local_rows, "mean_tokens": round(mean_tok, 1), "gpu": GPU,
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(plan, open(plan_p, "w"), indent=2)
        vol.commit()
    print("plan:", plan, flush=True)

    rows = rows_all[:plan["rows"]]
    batches, total_micro = L.batch_order([len(r["tokens"]) for r in rows], c["batch"], c["accum"], c["seed"])
    total_updates = total_micro // c["accum"]
    warm = max(1, total_updates // 20)
    opt = L.MlxAdamW(params, lambda s: L.mlx_lr(s, c["lr"], c["lr_end"], warm, total_updates))

    done = 0
    if os.path.exists(f"{ck}/progress.json"):
        prog = json.load(open(f"{ck}/progress.json"))
        done = prog["micro_batches_done"]
        st = load_file(f"{ck}/optimizer.safetensors")
        opt.state.update(L.from_mlx(model, load_file(f"{ck}/adapters.safetensors"), st))
        opt.step = int(st["step"])
        print(f"resumed at micro-batch {done} (optimizer step {opt.step})", flush=True)

    def save(g):
        ad, st = L.to_mlx(model, opt.state)
        st["step"] = np.array(opt.step, dtype=np.uint64)
        st["learning_rate"] = np.array(opt.lr, dtype=np.float32)
        save_file(ad, f"{ck}/adapters.safetensors")
        save_file(st, f"{ck}/optimizer.safetensors")
        json.dump({"micro_batches_done": g, "of": total_micro, "rows": plan["rows"], "batch": c["batch"],
                   "accum": c["accum"], "seed": c["seed"], "where": f"modal {GPU}",
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{ck}/progress.json", "w"))
        vol.commit()

    log = open(f"{ck}/metrics_modal.jsonl", "a")
    t0, tok, ltot, lcount = time.time(), 0, 0.0, 0
    g = done
    while g < total_micro and time.time() < deadline:
        ids, off, ln, n = make_batch(batches[g], rows)
        loss, _ = L.masked_loss(model, ids, off, ln)
        (loss / c["accum"]).backward()
        ltot += loss.item(); lcount += 1; tok += n
        g += 1
        if g % c["accum"] == 0:
            opt.update(c["accum"])
        if g % 10 == 0:
            rec = {"micro_batch": g, "of": total_micro, "train_loss": ltot / lcount, "learning_rate": opt.lr,
                   "tokens_per_second": tok / (time.time() - t0), "where": "modal"}
            log.write(json.dumps(rec) + "\n"); log.flush()
            if g % 100 == 0:
                print(rec, flush=True)
            ltot, lcount = 0.0, 0
        if g % c["save_every"] == 0:
            save(g)
    # stop on a whole optimizer step so the Mac continues cleanly
    g -= g % c["accum"]
    for p in params:
        p.grad = None
    if g % c["save_every"] != 0 or g == total_micro:
        save(g)
    log.close(); vol.commit()
    print(f"MODAL_STOP at {g}/{total_micro} micro-batches after {(time.time() - t_start) / 60:.1f} min", flush=True)
    return {"done": g, "of": total_micro, "plan": plan}


@app.local_entrypoint()
def main(budget_usd: float = 1.7, local_rows: int = 6000, fetch_only: bool = False):
    budget_s = budget_usd / USD_PER_HOUR * 3600
    if not fetch_only:
        names = {e.path for e in vol.listdir("/", recursive=True)}
        if "data/train.jsonl" not in names:
            with vol.batch_upload() as up:
                up.put_file("data/sft/train.jsonl", "/data/train.jsonl")
                up.put_file("data/sft/valid.jsonl", "/data/valid.jsonl")
            print("uploaded data/sft to the volume")
        print(f"budget ${budget_usd} -> {budget_s / 60:.0f} min on {GPU}")
        # hard stop slightly after the internal deadline, so a hang can't spend more than the budget
        hard = int(budget_s + 120)
        print(train.with_options(timeout=hard).remote(budget_s, local_rows))
    os.makedirs("work/adapters", exist_ok=True)
    for f in ["adapters.safetensors", "optimizer.safetensors", "progress.json", "plan.json", "metrics_modal.jsonl"]:
        with open(f"work/adapters/{f}" if f != "metrics_modal.jsonl" else "work/logs/metrics_modal.jsonl", "wb") as fh:
            for chunk in vol.read_file(f"ckpt/{f}"):
                fh.write(chunk)
    plan = json.load(open("work/adapters/plan.json"))
    size = {"rows": plan["rows"], "hours": None, "source": "modal plan (Modal rows + local rows)", **plan}
    json.dump(size, open("work/size.json", "w"), indent=2)
    print("checkpoint downloaded to work/adapters/; work/size.json rows =", plan["rows"])
    print(open("work/adapters/progress.json").read())
