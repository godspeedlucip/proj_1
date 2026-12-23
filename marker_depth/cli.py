"""Select a physical card before torch initializes CUDA."""
import argparse
import os
from pathlib import Path
import re
import subprocess


def select_device(name):
    if name != "cpu":
        if not re.fullmatch(r"cuda:[0-9]+", name):
            raise ValueError("use --device cpu or --device cuda:N (physical GPU index)")
        uuid = subprocess.check_output(
            ["nvidia-smi", "--id=" + name.split(":")[1], "--query-gpu=uuid", "--format=csv,noheader"],
            text=True).strip()
        if not re.fullmatch("GPU-[a-fA-F0-9-]+", uuid):
            raise RuntimeError(f"invalid GPU identifier {uuid}")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        print(name, uuid, "-> cuda:0", flush=True)
    import torch
    torch.set_num_threads(2)
    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("expected one visible CUDA device with BF16 support")
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda", 0)


def distinct(values):
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate run {values}")
    return values


def main(argv):
    parser = argparse.ArgumentParser(description="400_6 marker-conditioned path-length regression")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("audit").add_argument("--workers", type=int, default=8)
    actions.add_parser("prepare")
    for name in ("smoke", "train", "queue", "predict", "evaluate", "diagnostics", "summarize", "verify"):
        p = actions.add_parser(name)
        if name not in ("summarize", "verify"):
            p.add_argument("--device", required=True)
        if name in ("smoke", "train"):
            p.add_argument("--arm", choices=list("TABCDEFGHJ"), default="E")
            p.add_argument("--seed", type=int, choices=(4101, 4102, 4103), default=4101)
        if name in ("smoke", "train", "queue"):
            p.add_argument("--micro", type=int, choices=range(1, 14), default=4)
            p.add_argument("--workers", type=int, default=4)
            if name == "smoke":
                p.add_argument("--steps", type=int, choices=range(2, 67), default=22)
            else:
                p.add_argument("--resume", action="store_true")
        if name in ("queue", "evaluate", "diagnostics", "summarize", "verify"):
            if name != "diagnostics":
                p.add_argument("--arms", nargs="+", choices=list("TABCDEFGHJ"), default=["E", "F"])
            p.add_argument("--seeds", type=int, choices=(4101, 4102, 4103), nargs="+", default=[4101,4102,4103])
        if name in ("evaluate", "diagnostics"):
            p.add_argument("--batch", type=int, default=4)
            p.add_argument("--workers", type=int, default=4)
        if name == "predict":
            p.add_argument("--checkpoint", required=True, type=Path)
            p.add_argument("--image", required=True, type=Path)
            p.add_argument("--xy", type=float, nargs=4)
            p.add_argument("--out", required=True, type=Path)
    a = parser.parse_args(argv)
    if hasattr(a, "device"):
        a.device = select_device(a.device)
    if hasattr(a, "seeds"):
        distinct(a.seeds)
        distinct(getattr(a, "arms", []))
    if a.action in ("audit", "prepare"):
        from . import data
        return data.audit(a.workers) if a.action == "audit" else data.prepare()
    if a.action in ("train", "queue", "smoke"):
        from .train import queue, run
        if a.action == "queue":
            return queue(a.arms, a.seeds, a.device, a.micro, a.workers, a.resume)
        return run(a.arm, a.seed, a.device, a.micro, a.workers, getattr(a, "resume", False),
                   getattr(a, "steps", 0))
    if a.action in ("evaluate", "diagnostics", "predict"):
        from .evaluate import evaluate, predict
        return predict(a) if a.action == "predict" else evaluate(a)
    from .report import summarize, verify
    return (verify if a.action == "verify" else summarize)(a.arms, a.seeds)
