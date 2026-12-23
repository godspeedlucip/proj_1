"""Paired, validation-free full-frame training. All schedules count optimizer steps."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import ROOT
from .data import Frames, RUN, augment, digest, prepared, read, write
from .losses import objective
from .network import AUX, DOUBLE, NO_POINTS, SCALE, DepthNet, architecture

SEEDS = (4101, 4102, 4103)
EPOCHS, STEPS, BATCH = 80, 66, 13
ORDER = "EFDJCBAGTH"


def draw(seed, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return rng.choice(8580, 858, replace=False), rng.integers(0, 4, size=STEPS)


def draw_hash(seed, epoch):
    return [hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for v in draw(seed, epoch)]


def lr(step):
    if step <= 132:
        return .001 * step / 132
    return 1e-5 + .000495 * (1 + math.cos(math.pi * (step - 132) / (STEPS * EPOCHS - 132)))


def folder(arm, seed):
    return RUN / "runs" / str(seed) / arm


def checkpoint(path, epoch=EPOCHS):
    return path / f"checkpoint_{epoch:04d}.pt"


def fingerprint(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_hashes():
    files = [ROOT / "marker_depth" / f"{name}.py" for name in ("data", "train", "prior", "network", "losses")]
    files += sorted((ROOT / "dynamic_network_architectures").rglob("*.py"))
    files.append(ROOT / "nnUNet/nnunetv2/utilities/get_network_from_plans.py")
    return {str(path.relative_to(ROOT)): digest(path) for path in files}


@contextmanager
def lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (path / "train.pid").write_text(f"{os.getpid()}\n")
        yield


class Trainer:
    def __init__(self, arm, seed, device, micro):
        if not 1 <= micro <= BATCH:
            raise ValueError("microbatch must be 1..13")
        self.arm, self.micro, self.device = arm, micro, device
        self.cuda = device.type == "cuda"
        torch.manual_seed(seed)
        self.net = DepthNet(arm, seed).to(device, memory_format=torch.channels_last)
        self.ema = deepcopy(self.net).requires_grad_(False).eval()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=.001, weight_decay=3e-5, fused=self.cuda)
        self.step = 0

    def update(self, batch, flip):
        self.opt.zero_grad(set_to_none=True)
        x, p, y = augment(*(t.to(self.device, non_blocking=True) for t in batch), int(flip))
        self.step += 1
        self.opt.param_groups[0]["lr"] = lr(self.step)
        sums = {}
        for i in range(0, len(x), self.micro):
            s = slice(i, i+self.micro)
            weight = len(x[s]) / len(x)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.cuda):
                pred = self.net.training_outputs(x[s], None if self.arm in NO_POINTS else p[s])
            terms = objective(pred, y[s], self.arm)
            (terms["loss"] * weight).backward()
            for key, value in terms.items():
                sums[key] = sums.get(key, 0) + weight * value.detach()
            del pred, terms
        sums["norm"] = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 5., foreach=True, error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), max(.02, 1/self.step))
        values = torch.stack(list(sums.values())).tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"non-finite loss at step {self.step}")
        return dict(zip(sums, values))

    def save(self, path, config):
        state = dict(config=config, step=self.step, epoch=self.step // STEPS,
                     weights=self.net.state_dict(), ema=self.ema.state_dict(),
                     optimizer=self.opt.state_dict(), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if self.cuda else None)
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(self, path, config):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if config != state["config"] or state["epoch"] != state["step"] // STEPS:
            raise ValueError("incompatible training checkpoint")
        self.net.load_state_dict(state["weights"])
        self.ema.load_state_dict(state["ema"])
        self.opt.load_state_dict(state["optimizer"])
        self.step = state["step"]
        torch.set_rng_state(state["cpu_rng"])
        if self.cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])


def config(trainer, seed, workers):
    arm = trainer.arm
    return dict(arm=arm, seed=seed, epochs=EPOCHS, steps=STEPS, effective_batch=BATCH,
                micro=trainer.micro, workers=workers, training_views=8580, sample_count=858,
                validation=False, save_every=10, input_points="off" if arm in NO_POINTS else "400_6_GT",
                mask_aux=arm in AUX, double=arm in DOUBLE, gradient=arm == "H", scale=SCALE,
                optimizer="AdamW", weight_decay=.00003, clip=5, ema="max(.02,1/step)",
                scheduler="warmup132, cosine 0.001 to 0.00001", dtype="bf16" if trainer.cuda else "fp32",
                version=str(torch.__version__), architecture=architecture(), code=source_hashes(),
                init=fingerprint(trainer.net), parameters=sum(p.numel() for p in trainer.net.parameters()),
                plan=digest(RUN / "plan.json"))


@torch.no_grad()
def check_reload(trainer, batch, path, cfg):
    x, p = (a[:1].to(trainer.device) for a in batch[:2])
    original = trainer.ema(x, p)
    restored = Trainer(trainer.arm, cfg["seed"], trainer.device, trainer.micro)
    restored.restore(path, cfg)
    reloaded = restored.ema(x, p)
    torch.testing.assert_close(original, reloaded, atol=0, rtol=0)
    if not torch.isfinite(original).all() or original.min() < 0 or original.shape != x.shape:
        raise ValueError("invalid smoke output")
    return dict(reloaded=True, shape=list(original.shape), max_mm=original.max().item(),
                checkpoint=digest(path), step=restored.step)


def run(arm, seed, device, micro=4, workers=4, resume=False, smoke_steps=0):
    smoke = bool(smoke_steps)
    path = RUN / "smoke" / arm if smoke else folder(arm, seed)
    with lock(path):
        rows = prepared("train")
        t = Trainer(arm, seed, device, micro)
        cfg = config(t, seed, workers)
        cfg["smoke"] = smoke
        existing = sorted(path.glob("checkpoint_*.pt"))
        if not smoke:
            if resume:
                if not existing:
                    raise FileNotFoundError("resume requires a numbered checkpoint")
                t.restore(existing[-1], cfg)
                if (t.step % (10*STEPS) or checkpoint(path, t.step//STEPS) != existing[-1]
                        or read(path / "config.json") != cfg):
                    raise ValueError("inconsistent checkpoint number or configuration")
            elif existing or (path / "config.json").exists():
                raise FileExistsError(path)
        write(path / "config.json", cfg)
        print("Start", path, "pid", os.getpid(), "micro", micro, "params", cfg["parameters"],
              "point source", cfg["input_points"], "step", t.step, flush=True)
        if t.cuda:
            torch.cuda.reset_peak_memory_stats()
        first = t.step // STEPS + 1
        last = first if smoke else EPOCHS
        # A private generator isolates loader worker seeding from the model RNG on resume.
        order = []
        loader = DataLoader(Frames(rows, arm not in NO_POINTS), sampler=order, batch_size=BATCH,
                            num_workers=workers, persistent_workers=workers > 0, pin_memory=t.cuda,
                            generator=torch.Generator().manual_seed(seed))
        for epoch in range(first, last + 1):
            indices, flips = draw(seed, epoch)
            nsteps = smoke_steps if smoke else STEPS
            order[:] = indices[:nsteps*BATCH].tolist()
            started = time.perf_counter()
            end = started
            timings, waits, history = [], [], []
            for i, batch in enumerate(loader):
                loaded = time.perf_counter()
                history.append(t.update(batch, flips[i]))
                now = time.perf_counter()
                timings.append(now-end)
                waits.append(loaded-end)
                end = now
                if i == 0 or (i+1) % 10 == 0:
                    print(f"epoch {epoch:02d} update {i+1:02d}/{nsteps} step {t.step} "
                          f"loss {history[-1]['loss']:.6f} lr {lr(t.step):.7f} {now-started:.2f}s", flush=True)
            if len(history) != nsteps:
                raise RuntimeError("incomplete effective batch sequence")
            skip = min(2, nsteps-1)
            record = dict(epoch=epoch, step=t.step, lr=lr(t.step), draws=draw_hash(seed, epoch),
                          views=len(order), seconds=end-started, measured_steps=nsteps-skip,
                          step_s=float(np.mean(timings[skip:])), data_wait_s=float(np.mean(waits[skip:])),
                          peak_MiB=torch.cuda.max_memory_allocated()/2**20 if t.cuda else 0,
                          means={k: float(np.mean([v[k] for v in history])) for k in history[0]})
            if smoke:
                file = path / "smoke.pt"
                t.save(file, cfg)
                record.update(check_reload(t, batch, file, cfg))
                write(path / "reload.json", record)
            else:
                write(path / f"epoch_{epoch:04d}.json", record)
                if epoch % 10 == 0:
                    file = checkpoint(path, epoch)
                    t.save(file, cfg)
                    write(file.with_suffix(".json"), dict(sha256=digest(file), step=t.step))
                    print("Saved", file, flush=True)
            print(json.dumps(record), flush=True)


def queue(arms, seeds, device, micro, workers, resume=False):
    for group in ("EF", ORDER[2:]):
        for seed in seeds:
            for arm in group:
                if arm not in arms:
                    continue
                path = folder(arm, seed)
                if resume and checkpoint(path).exists():
                    continue
                restart = resume and any(path.glob("checkpoint_*.pt"))
                run(arm, seed, device, micro, workers, resume=restart)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
