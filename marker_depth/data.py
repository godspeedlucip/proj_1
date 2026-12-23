"""Bind only the current 400_6 images and ground truth points to the Siddon labels."""
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from . import PROJECT

MANIFEST = Path("/data2/liuyang/stent/proj_1/phase2_400_6/manifest.json")
MM = PROJECT / "training_data/training/nnunet/phase2/Dataset505_Phase14002PredictedMarkers"
RUN = PROJECT / "model_outputs/models/phase2_nnunet/marker_depth_4006_v1"
REPORT = PROJECT / "test_results/phase2_marker_depth_4006_v1"
SOURCES = {MANIFEST: "3fee46b6f18ad8de713b284515e3184945265f04ff744c027fb4bb74e3259872",
           MM / "manifest.json": "63be07f087c8d18e222ead7628dc37e77d06b248d433dd0ea713acea07060e07"}
SHAPE = (1056, 1056)
COUNTS = dict(train=8580, val=1200, test=2430)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def join(rows, labels, base):
    index = {(r["case_id"], r["view_id"]): r for r in labels}
    if len(index) != len(labels):
        raise ValueError("duplicate depth label")
    pairs = []
    for r in rows:
        old = index.pop((r["case"], r["view"]), None)
        if not old or (r["angle"], r["split"], r["series"]) != (
                old["angle_deg"], old["split"], old["stent_series"]):
            raise ValueError(f"unpaired projection {r}")
        pairs.append(dict(r, depth=str(base / old["depth"])))
    if index:
        raise ValueError("extra depth labels")
    return pairs


def sources():
    result = {str(path): digest(path) for path in SOURCES}
    if result != {str(path): h for path, h in SOURCES.items()}:
        raise ValueError("manifest digest changed")
    return result


def metadata(r):
    return Path(r["image"]).parents[2] / "marker_metadata" / f"{r['view']:03d}.json"


def geometry_check(r, old_image):
    src = Path(r["image"]).parents[2]
    old = Path(old_image).parents[2]
    keys = ("sample", "split", "stent_series", "marker_centres_ijk", "angles_deg",
            "implant_tigre_offOrigin_mm", "target_affine", "upright", "head_shape_xyz")
    a, b = [read(folder / "projection.json") for folder in (src, old)]
    patch = digest(src / "stent_patch.nii.gz")
    receipt = MM / "depth" / r["case"] / "receipt.json"
    if (patch != digest(old / "stent_patch.nii.gz") or any(a[k] != b[k] for k in keys)
            or len(read(receipt)["samples"]) != 30):
        raise ValueError(f"projection mismatch {r['case']}")
    return dict(patch=patch, current=digest(src / "projection.json"),
                original=digest(old / "projection.json"), receipt=digest(receipt))


def load(path, expected=None):
    import io
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if expected and sha != expected:
        raise ValueError(f"input changed {path}")
    a = tifffile.imread(io.BytesIO(data), maxworkers=1)
    if a.dtype != np.float32 or a.shape != SHAPE or not np.isfinite(a).all():
        raise ValueError(f"invalid TIFF {path}")
    return a, sha


def check(r):
    _, im = load(r["image"])
    mask, binary = load(r["mask"])
    depth, mm = load(r["depth"])
    meta = read(metadata(r))
    centers = np.asarray(meta["marker_centers_rc"])[:, ::-1]
    pts = np.asarray(r["points"])
    rc = np.asarray(meta["marker_pixels_rc"])
    err = min(np.linalg.norm(pts - z, axis=1).max() for z in (centers, centers[::-1]))
    if (pts.shape != (2, 2) or centers.shape != (2, 2) or not 0 <= err < 4 or
            not ((pts >= 0) & (pts <= 1055)).all() or np.array_equal(*pts) or
            meta["angle_deg"] != r["angle"] or meta["view_index"] != r["view"] or
            not ((rc >= 0) & (rc < 1056)).all() or not mask[tuple(rc.T)].all() or
            depth.min() < 0 or not np.array_equal(depth > 0, mask) or depth.max() <= 0):
        raise ValueError((r["case"], r["view"], err))
    return dict(image=im, mask=binary, depth=mm, metadata=digest(metadata(r)),
                error=float(err), peak=float(depth.max()))


def audit(workers=8):
    manifests = sources()
    labels = read(MM / "manifest.json")
    if labels["depth_definition"] != "Siddon line integral of 0/1 stent occupancy including both markers (mm)":
        raise ValueError("unknown depth unit")
    rows = join(read(MANIFEST)["rows"], labels["samples"], MM)
    if Counter(r["split"] for r in rows) != COUNTS or len({r["case"] for r in rows}) != 407:
        raise ValueError("wrong cohort")
    old = {r["case_id"]: r["image"] for r in labels["samples"] if r["view_id"] == 0}
    for r in rows:
        if (r["case"] not in labels["fold"][r["split"]] or r["view"] not in range(30)
                or r["angle"] != 10 * (1 + r["view"])
                or Path(r["depth"]) != MM / "depth" / r["case"] / f"{r['angle']:03d}.tif"):
            raise ValueError(r)
    print("Paired", len(rows), "views. Verifying 407 geometries...", flush=True)
    receipts = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cases = [r for r in rows if r["view"] == 0]
        checks = pool.map(lambda r: geometry_check(r, old[r["case"]]), cases)
        for r, g in zip(cases, checks):
            receipts[r["case"]] = g
        print("Geometry verified. Reading all image, mask and depth TIFFs...", flush=True)
        for i, result in enumerate(pool.map(check, rows)):
            rows[i]["hashes"] = result
            if (i + 1) % 300 == 0:
                print("Checked", i + 1, flush=True)
    peak = max(r["hashes"]["peak"] for r in rows if r["split"] == "train")
    if peak != labels["target_scale"]:
        raise ValueError("training scale mismatch")
    write(RUN / "index.json", rows)
    info = dict(manifests=manifests, index=digest(RUN / "index.json"), counts=COUNTS, scale=peak,
                geometry=receipts, max_error_px=max(r["hashes"]["error"] for r in rows))
    write(RUN / "audit.json", info)
    print("Audit complete", COUNTS, info["max_error_px"], flush=True)


def prepare():
    from .network import SCALE, architecture
    info = read(RUN / "audit.json")
    if (sources() != info["manifests"] or info["index"] != digest(RUN / "index.json")
            or info["counts"] != COUNTS or info["scale"] != SCALE):
        raise ValueError("incompatible data audit")
    rows = read(RUN / "index.json")
    plan = dict(audit=digest(RUN / "audit.json"), architecture=architecture(), shape=SHAPE,
                scale_mm=SCALE, point_source="400_6.rows.points", normalization="raw + per-image z-score",
                targets="Siddon mm including both markers", counts=COUNTS)
    for split in ("train", "test"):
        path = RUN / (split + ".json")
        write(path, [r for r in rows if r["split"] == split])
        plan[split] = digest(path)
    write(RUN / "plan.json", plan)
    print("Prepared", plan["counts"], "full-resolution TIFF references")


def prepared(split):
    plan = read(RUN / "plan.json")
    path = RUN / (split + ".json")
    if (plan["audit"] != digest(RUN / "audit.json") or read(RUN / "audit.json")["manifests"] != sources()
            or plan[split] != digest(path)):
        raise ValueError("stale preprocessed index")
    rows = read(path)
    if len(rows) != COUNTS[split] or any(r["split"] != split for r in rows):
        raise ValueError("wrong split")
    return rows


class Frames:
    """Decode files lazily and check hashes on the same bytes passed to the decoder."""
    def __init__(self, rows, points=True):
        self.rows = rows
        self.points = points

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        r = self.rows[i]
        def channel(key):
            a = load(r[key], r["hashes"][key])[0]
            return torch.from_numpy(a[None])
        p = torch.tensor(r["points"], dtype=torch.float32) if self.points else torch.zeros(2, 2)
        return channel("image"), p, channel("depth")


def augment(x, p, y, flags):
    if not flags:
        return x, p, y
    dims = []
    p = p.clone()
    for axis in range(2):
        if flags & (1 << axis):
            dims.append(-1 - axis)
            p[..., axis] = x.shape[-1 - axis] - 1 - p[..., axis]
    return x.flip(dims), p, y.flip(dims)
