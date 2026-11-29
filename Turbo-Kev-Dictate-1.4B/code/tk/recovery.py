"""Atomic optimizer-boundary snapshots, on the internal disk for managed runs."""
import hashlib
import os
from pathlib import Path

import torch

from tk import control


class Recovery:
    def __init__(self, stage, args):
        self.stage = stage
        self.path = None
        if control.session() is None:
            return
        output = str(Path(args.out).resolve())
        key = hashlib.sha256(os.fsencode(output)).hexdigest()[:12]
        self.path = control.root() / f"{stage}-{key}.pt"
        self.config = {k: v for k, v in vars(args).items() if k not in {"resume", "eval_every"}}
        # Detect a regenerated or replaced dataset before skipping completed batches.
        for name in ("train", "valid"):
            self.config[name] = hashlib.sha256(Path(getattr(args, name)).read_bytes()).hexdigest()

    def available(self):
        return self.path is not None and self.path.is_file()

    def restore(self, model, opt, state, rng=None):
        if not self.available():
            return state
        data = torch.load(self.path, map_location="cpu", weights_only=True)
        if self.config != data["config"]:
            raise ValueError(f"Training options or data differ from saved checkpoint {self.path}")
        if state["step"] > data["state"]["step"]:
            return state
        params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        if params.keys() != data["params"].keys():
            raise ValueError("Trainable parameters differ from the checkpoint")
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(data["params"][k])
        opt.load_state_dict(data["optimizer"])
        if rng is not None:
            rng.setstate(data["sampler"])
        torch.set_rng_state(data["cpu_rng"])
        torch.mps.set_rng_state(data["mps_rng"])
        print(f'Restored {self.stage} checkpoint at step {data["state"]["step"]}.', flush=True)
        return data["state"]

    def after_step(self, model, opt, state, rng=None, *, evaluated=False):
        if self.path is None:
            return
        step = state["step"]
        if step % 20 and not evaluated and not control.requested():
            return
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            torch.save({
                "config": self.config, "state": state,
                "params": {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                "optimizer": opt.state_dict(), "cpu_rng": torch.get_rng_state(),
                "mps_rng": torch.mps.get_rng_state(), "sampler": rng.getstate() if rng else None,
            }, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, self.path)
        if control.requested():
            control.finish_pause(f"Saved {self.stage} step {step}. Training stopped.")
