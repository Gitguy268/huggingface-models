"""LoRA SFT of the K2-Horizon MoE with mlx-lm's trainer on pre-tokenized (tokens, offset) rows.

  python scripts/train.py --dry-run            # build model + LoRA + data, one forward loss, no update
  python scripts/train.py --speedtest 30       # 30 micro-batches, writes work/size.json (rows for --hours)
  python scripts/train.py                      # train on the first N rows (N from work/size.json)

Resumable: every --save-every micro-batches it writes the adapter, the optimizer state
(AdamW moments + step, so the LR schedule continues) and the position in the fixed batch order
to work/adapters/. Running it again continues from there.
"""
import argparse, json, math, os, sys, time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm import load
from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, default_loss, train
from mlx_lm.tuner.utils import build_schedule, linear_to_lora_layers

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="work/base-mlx")
ap.add_argument("--data", default="data/sft")
ap.add_argument("--out", default="work/adapters")
ap.add_argument("--rows", type=int, default=0, help="train rows to use (0 = from work/size.json)")
ap.add_argument("--hours", type=float, default=8.0, help="speedtest: training-time budget")
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lr-end", type=float, default=1e-6)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--max-seq", type=int, default=2048)
ap.add_argument("--save-every", type=int, default=200, help="micro-batches; must be a multiple of --accum")
ap.add_argument("--eval-every", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--speedtest", type=int, default=0)
a = ap.parse_args()
assert a.save_every % a.accum == 0

LORA_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj"]
# The router (mlp.gate) is left out on purpose: with top-1 routing and norm_topk_prob the
# chosen expert's weight is always exactly 1, so the router never receives a gradient.


def read_rows(path):
    with open(path) as f:
        return [(r["tokens"], r["offset"]) for r in map(json.loads, f)]


train_all = read_rows(f"{a.data}/train.jsonl")
valid = read_rows(f"{a.data}/valid.jsonl")
lens = np.array([len(t) for t, _ in train_all])

if a.speedtest:
    rows = len(train_all)
elif a.rows:
    rows = a.rows
elif os.path.exists("work/size.json"):
    rows = json.load(open("work/size.json"))["rows"]
elif a.dry_run:
    rows = len(train_all)
else:
    sys.exit("work/size.json missing: run `./run.sh speedtest` first (or pass --rows N)")
rows = min(rows, len(train_all))
train_set = train_all[:rows]  # prep_data.py ordered the rows so every prefix keeps the source mix

# Fixed batch order (length-sorted buckets, shuffled once) so a resume skips exactly what was done.
order = sorted(range(len(train_set)), key=lambda i: len(train_set[i][0]))
batches = [order[i:i + a.batch] for i in range(0, len(order) - a.batch + 1, a.batch)]
rng = np.random.default_rng(a.seed)
batches = [batches[i] for i in rng.permutation(len(batches))]
total_micro = len(batches) - len(batches) % a.accum   # one epoch, whole optimizer steps only
total_updates = total_micro // a.accum

state_path = f"{a.out}/progress.json"
done = 0
if not (a.dry_run or a.speedtest) and os.path.exists(state_path):
    prog = json.load(open(state_path))
    if prog["rows"] != rows or prog["batch"] != a.batch or prog["accum"] != a.accum or prog["seed"] != a.seed:
        sys.exit(f"{state_path} was made with different settings: {prog}")
    done = prog["micro_batches_done"]
if done >= total_micro:
    print(f"training already finished ({done}/{total_micro} micro-batches)"); sys.exit(0)

seen_tokens = [0]


def make_iter(dataset_is_train):
    def it(dataset, batch_size, max_seq_length, loop=False, seed=None, comm_group=None):
        if dataset_is_train(dataset):
            todo = batches[done:total_micro] if not a.speedtest else batches[:a.speedtest]
        else:
            idx = sorted(range(len(dataset)), key=lambda i: len(dataset[i][0]))
            todo = [idx[i:i + batch_size] for i in range(0, len(idx) - batch_size + 1, batch_size)]
        while True:
            for b in todo:
                toks = [dataset[j][0][:max_seq_length] for j in b]
                offs = [dataset[j][1] for j in b]
                L = max(len(t) for t in toks)
                L = min(1 + 32 * ((L + 31) // 32), max_seq_length)
                arr = np.zeros((len(b), L), np.int32)
                for r, t in enumerate(toks):
                    arr[r, :len(t)] = t
                if dataset_is_train(dataset):
                    seen_tokens[0] += sum(len(t) for t in toks)
                yield mx.array(arr), mx.array([[o, len(t)] for o, t in zip(offs, toks)])
            if not loop:
                break
    return it


mx.random.seed(a.seed)
model, tok = load(a.model, trust_remote_code=True)
model.freeze()
lora = {"rank": a.rank, "scale": a.scale, "dropout": a.dropout, "keys": LORA_KEYS}
linear_to_lora_layers(model, len(model.layers), lora)
n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
n_lora_layers = sum(1 for k, _ in tree_flatten(model.trainable_parameters()) if k.endswith("lora_a"))
assert n_lora_layers == len(LORA_KEYS) * len(model.layers), n_lora_layers
print(f"rows {rows}/{len(train_all)} (mean {lens[:rows].mean():.0f} tok), valid {len(valid)}, "
      f"micro-batches {total_micro}, optimizer steps {total_updates}, trainable {n_train / 1e6:.2f}M, "
      f"resume at {done}", flush=True)

if a.dry_run:
    b, l = next(make_iter(lambda d: True)(train_set, a.batch, a.max_seq))
    loss, ntok = default_loss(model, b, l)
    mx.eval(loss)
    print(f"DRY RUN OK: batch {tuple(b.shape)}, loss {loss.item():.4f} over {ntok.item()} answer tokens, "
          f"peak memory {mx.get_peak_memory() / 1e9:.2f} GB")
    assert math.isfinite(loss.item())
    sys.exit(0)

warm = max(1, total_updates // 20)
sched = build_schedule({"name": "cosine_decay", "arguments": [a.lr, max(1, total_updates - warm), a.lr_end],
                        "warmup": warm, "warmup_init": a.lr * 0.01})
opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
os.makedirs(a.out, exist_ok=True)

if done:
    saved_ad = mx.load(f"{a.out}/adapters.safetensors")
    want = dict(tree_flatten(model.trainable_parameters()))
    assert set(saved_ad) == set(want), f"adapter keys differ: {sorted(set(saved_ad) ^ set(want))[:6]}"
    bad = [k for k in want if tuple(want[k].shape) != tuple(saved_ad[k].shape)]
    assert not bad, f"adapter shapes differ: {bad[:6]}"
    model.load_weights(list(saved_ad.items()), strict=False)
    opt.init(model.trainable_parameters())
    saved = mx.load(f"{a.out}/optimizer.safetensors")
    keys = [k for k, _ in tree_flatten(opt.state)]
    missing = [k for k in keys if k not in saved]
    assert not missing, missing[:5]
    opt.state = tree_unflatten([(k, saved[k]) for k in keys])
    assert int(opt.state["step"].item()) == done // a.accum, (opt.state["step"], done)
    print(f"resumed adapter + optimizer at micro-batch {done} (optimizer step {done // a.accum})", flush=True)

if not a.speedtest:
    json.dump({"fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": lora,
               "model": a.model, "rows": rows, "lr": a.lr, "lr_end": a.lr_end, "batch": a.batch,
               "accum": a.accum, "max_seq": a.max_seq, "seed": a.seed, "micro_batches": total_micro,
               "optimizer_steps": total_updates}, open(f"{a.out}/adapter_config.json", "w"), indent=2)

t0 = time.time()
log = open("work/logs/metrics.jsonl", "a") if not a.speedtest else None


class CB(TrainingCallback):
    def on_train_loss_report(self, info):
        g = done + info["iteration"]
        info = dict(info, micro_batch=g, of=total_micro, wall=time.time() - t0, total_tokens=seen_tokens[0])
        if log:
            log.write(json.dumps(info) + "\n"); log.flush()
        if not a.speedtest and g % a.save_every == 0:
            self.save(g)

    def on_val_loss_report(self, info):
        if log:
            log.write(json.dumps(dict(info, micro_batch=done + info["iteration"])) + "\n"); log.flush()

    def save(self, g):
        mx.save_safetensors(f"{a.out}/adapters.safetensors", dict(tree_flatten(model.trainable_parameters())))
        mx.save_safetensors(f"{a.out}/optimizer.safetensors", dict(tree_flatten(opt.state)))
        mx.save_safetensors(f"{a.out}/{g:07d}_adapters.safetensors",
                            dict(tree_flatten(model.trainable_parameters())))
        json.dump({"micro_batches_done": g, "of": total_micro, "rows": rows, "batch": a.batch,
                   "accum": a.accum, "seed": a.seed, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(state_path, "w"))


iters = a.speedtest if a.speedtest else total_micro - done
report = 10 if not a.speedtest else 5
args = TrainingArgs(batch_size=a.batch, iters=iters, val_batches=-1 if not a.speedtest else 0,
                    steps_per_report=report, steps_per_eval=a.eval_every if not a.speedtest else 10**9,
                    steps_per_save=10**9, max_seq_length=a.max_seq,
                    adapter_file=f"{a.out}/adapters.safetensors" if not a.speedtest else "work/speedtest_adapters.safetensors",
                    grad_checkpoint=True, grad_accumulation_steps=a.accum)
cb = CB()
is_train = lambda d: d is train_set
train(model, opt, train_set, valid if not a.speedtest else None, args=args,
      iterate_batches=make_iter(is_train), training_callback=cb)

if a.speedtest:
    secs = time.time() - t0
    # secs includes load + compile time, which makes the estimate a little conservative
    tps = seen_tokens[0] / secs
    budget = tps * a.hours * 3600 * 0.9          # 10% for validation passes and thermal slowdown
    mean_tok = float(lens.mean())
    n = int(min(len(train_all), budget / mean_tok))
    n -= n % (a.batch * a.accum)
    res = {"rows": n, "hours": a.hours, "tokens_per_second": round(tps, 1),
           "mean_tokens_per_row": round(mean_tok, 1), "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
           "speedtest_micro_batches": a.speedtest, "speedtest_seconds": round(secs, 1),
           "available_rows": len(train_all)}
    json.dump(res, open("work/size.json", "w"), indent=2)
    os.remove("work/speedtest_adapters.safetensors") if os.path.exists("work/speedtest_adapters.safetensors") else None
    print("SPEEDTEST", json.dumps(res))
else:
    cb.save(total_micro)
    print(f"TRAIN_DONE {total_micro} micro-batches, {total_updates} optimizer steps", flush=True)
