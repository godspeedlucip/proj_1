"""Single-image millimetre export and end-of-training evaluation."""
import time

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader

from .data import Frames, MANIFEST, REPORT, RUN, digest, metadata, prepared, read, write
from .network import DepthNet, NO_POINTS, SCALE
from .train import EPOCHS, STEPS, checkpoint, folder, source_hashes

DIAGNOSTICS = ("gt", "jitter2", "swap", "missing", "off", "mismatch")


def load_model(path, device, identity=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["scale"] != SCALE:
        raise ValueError("wrong depth scale")
    if identity is not None:
        if ((cfg["arm"], cfg["seed"]) != identity or cfg["smoke"] or state["step"] != EPOCHS*STEPS
                or state["epoch"] != EPOCHS or cfg["plan"] != digest(RUN / "plan.json")
                or cfg["code"] != source_hashes() or read(path.with_suffix(".json"))["sha256"] != digest(path)):
            raise ValueError(f"not a matching final EMA checkpoint {path}")
    net = DepthNet(cfg["arm"], cfg["seed"])
    net.load_state_dict(state["ema"], strict=True)
    return net.to(device, memory_format=torch.channels_last).eval()


def image_points(image, xy):
    if xy is not None:
        return torch.tensor(xy, dtype=torch.float32).reshape(1,2,2)
    path = str(image.resolve())
    matches = [r for r in read(MANIFEST)["rows"] if r["image"] == path]
    if len(matches) != 1:
        raise ValueError("image has no unique 400_6 ground truth, supply --xy x1 y1 x2 y2")
    return torch.tensor([matches[0]["points"]], dtype=torch.float32)


@torch.inference_mode()
def predict(args):
    dest = args.out / "depth_mm.tif"
    if dest.exists():
        raise FileExistsError(dest)
    model = load_model(args.checkpoint, args.device)
    x = tifffile.imread(args.image)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite single-channel image")
    points = None if model.arm in NO_POINTS else image_points(args.image, args.xy)
    out = model(torch.tensor(x, dtype=torch.float32, device=args.device)[None, None], points)
    mm = out[0,0].cpu().numpy()
    if mm.shape != x.shape or not np.isfinite(mm).all() or mm.min() < 0:
        raise RuntimeError("invalid output")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as handle:
        tifffile.imwrite(handle, mm, photometric="minisblack")
    print(dest, mm.shape, mm.dtype, float(mm.min()), float(mm.max()), "mm")


def prompts(rows, mode):
    if mode == "off":
        return None
    pairs = torch.tensor([r["points"] for r in rows], dtype=torch.float32)
    if mode == "gt":
        return pairs
    if mode == "swap":
        return pairs.flip(1)
    if mode == "missing":
        pairs[:,1] = torch.nan
        return pairs
    if mode == "jitter2":
        rng = np.random.default_rng(20261214)
        return pairs + torch.tensor(rng.normal(0, 2, size=pairs.shape), dtype=pairs.dtype)
    if mode == "mismatch":
        cases = sorted({r["case"] for r in rows})
        successor = dict(zip(cases, cases[1:] + cases[:1]))
        index = {(r["case"], r["view"]): i for i,r in enumerate(rows)}
        return pairs[[index[successor[r["case"]], r["view"]] for r in rows]]
    raise ValueError(mode)


def prompt_quality(points, target):
    """Endpoint errors are paired by the better of the two point orderings."""
    if points is None:
        points = torch.full_like(target, torch.nan)
    valid = ((points >= 0) & (points < 1056)).all((1, 2)) & (points[:, 0] != points[:, 1]).any(1)
    errors = torch.minimum(*[(points - t).norm(dim=-1).mean(1) for t in (target, target.flip(1))])
    records = [dict(prompt_valid=ok, endpoint_error_px=e if ok else None)
               for ok,e in zip(valid.tolist(), errors.tolist())]
    summary = dict(fallback_count=int((~valid).sum()), median_px=None, p95_px=None)
    if valid.any():
        median, p95 = torch.quantile(errors[valid], torch.tensor([.5, .95])).tolist()
        summary.update(median_px=median, p95_px=p95)
    return records, summary


def statistics(q, y, marker):
    fg = y > 0
    body = fg & ~marker
    detected = (q >= .10) & ~marker
    delta = (q - y).abs()
    sq = delta.square()
    def total(t):
        return t.sum((1,2,3), dtype=torch.float64)
    dice = 2 * total(detected & body) / (total(detected) + total(body)).clamp_min(1)
    metrics = dict(body_dice=dice, body_n=total(body), fg_n=total(fg),
                   body_sae=total(delta * body), body_sse=total(sq * body),
                   fg_sse=total(sq * fg), bg_sae=total(delta * ~fg), full_sse=total(sq))
    values = torch.stack(list(metrics.values()), 1).tolist()
    return [dict(zip(metrics, row), n=y[0].numel()) for row in values]


class ScoringFrames(Frames):
    def __getitem__(self, i):
        r = self.rows[i]
        path = metadata(r)
        if digest(path) != r["hashes"]["metadata"]:
            raise ValueError(f"marker metadata changed {path}")
        x, _, y = super().__getitem__(i)
        mask = torch.zeros_like(y, dtype=torch.bool)
        indices = torch.tensor(read(path)["marker_pixels_rc"], dtype=torch.long)
        mask[0, indices[:,0], indices[:,1]] = True
        return x, y, mask


def output_path(arm, seed, mode, diagnostics=False):
    base = REPORT / str(seed) / arm
    if diagnostics:
        base = base / "diagnostics"
    return base / f"{mode}.json"


@torch.inference_mode()
def evaluate(a):
    from .report import patients, means
    rows = prepared("test")
    diag = a.action == "diagnostics"
    arms = ["E"] if diag else a.arms
    if any(not checkpoint(folder(arm, seed)).is_file() for arm in arms for seed in a.seeds):
        raise FileNotFoundError("finish all selected runs before evaluating")
    cuda = a.device.type == "cuda"
    loader = DataLoader(ScoringFrames(rows, points=False), batch_size=a.batch, num_workers=a.workers,
                        persistent_workers=a.workers > 0, pin_memory=cuda)
    for seed in a.seeds:
        for arm in arms:
            path = checkpoint(folder(arm, seed))
            net = load_model(path, a.device, (arm, seed))
            default = "off" if arm in NO_POINTS else "gt"
            modes = DIAGNOSTICS if diag else (default,)
            pairs = {k: prompts(rows, k) for k in modes}
            views = {k: [] for k in modes}
            seconds = {k: 0. for k in modes}
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for x, y, marker in loader:
                i = len(views[default])
                x, y, marker = [t.to(a.device, non_blocking=True) for t in (x, y, marker)]
                ref = {}
                for k in modes:
                    p = None if pairs[k] is None else pairs[k][i:i+len(x)].to(a.device)
                    if cuda:
                        torch.cuda.synchronize()
                    tic = time.perf_counter()
                    q = net(x, p)
                    if cuda:
                        torch.cuda.synchronize()
                    seconds[k] += time.perf_counter() - tic
                    if k in ("gt", "missing"):
                        ref[k] = q
                    if k in ("swap", "off") and diag:
                        torch.testing.assert_close(q, ref["gt" if k == "swap" else "missing"], rtol=1e-5, atol=1e-6)
                    for r, values in zip(rows[i:i+len(x)], statistics(q, y, marker), strict=True):
                        views[k].append(dict(case=r["case"], series=r["series"], view=r["view"], **values))
            elapsed = time.perf_counter() - start
            for k in modes:
                quality = None
                if diag:
                    details, quality = prompt_quality(pairs[k], pairs["gt"])
                    for view, detail in zip(views[k], details, strict=True):
                        view.update(detail)
                grouped = patients(views[k])
                if len(grouped) != 81 or len(views[k]) != 2430:
                    raise ValueError("incomplete test set")
                record = dict(seed=seed, arm=arm, mode=k, checkpoint=digest(path), batch=a.batch,
                              images_s=len(rows)*len(modes)/elapsed, model_ms=1e3*seconds[k]/len(rows),
                              peak_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0,
                              prompt_quality=quality, patients=grouped, views=views[k], metrics=means(grouped))
                write(output_path(arm, seed, k, diagnostics=diag), record)
                print(arm, seed, k, record["metrics"], flush=True)
