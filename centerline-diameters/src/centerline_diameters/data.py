import ast
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class Resize:
    original: tuple
    shape: tuple

    @property
    def scale(self):
        return np.asarray(self.shape[::-1]) / self.original[::-1]

    def forward(self, xy):
        return (np.asarray(xy) + .5) * self.scale - .5

    def inverse(self, xy):
        return (np.asarray(xy) + .5) / self.scale - .5

    def array(self, a, order):
        y, x = np.indices(self.shape)
        p = self.inverse(np.stack((x, y), -1))
        return map_coordinates(a, [p[..., 1], p[..., 0]], order=order, mode="nearest")


@dataclass
class Sample:
    image: np.ndarray
    mask: np.ndarray
    other: np.ndarray
    polyline: np.ndarray
    tips: np.ndarray
    transform: Resize
    record: dict


def read_gray(v):
    if isinstance(v, (str, Path)):
        with Image.open(v) as image:
            return np.asarray(image.convert("L"), dtype=np.float32) / 255
    return np.asarray(v, dtype=np.float32)


def validate_groups(records):
    groups, frames, objects = {}, {}, set()
    for r in records:
        group, frame, obj, split = (r[k] for k in ("group_id", "image_id", "object_id", "split"))
        if groups.setdefault(group, split) != split or frames.setdefault(frame, (group, split)) != (group, split):
            raise ValueError("group or image crosses split")
        if (frame, obj) in objects:
            raise ValueError("duplicate image/object")
        if split not in {"train", "val", "test"} or not r["label_source"]:
            raise ValueError("invalid split or label source")
        objects.add((frame, obj))


def load_manifest(path):
    path = Path(path)
    records = json.loads(path.read_text(encoding="utf-8"))
    for r in records:
        for key in ("image", "mask", "other"):
            if isinstance(r.get(key), str):
                r[key] = str(path.parent / r[key])
    validate_groups(records)
    return records


def tube(shape, points, radii):
    from scipy.spatial import cKDTree
    from .geometry import arc_points
    dense = arc_points(points, max(2, int(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()*4)+1))
    y,x = np.indices(shape)
    d, i = cKDTree(dense).query(np.c_[x.ravel(),y.ravel()])
    radii = np.broadcast_to(radii, (len(dense),)) if np.ndim(radii) == 0 else np.interp(
        np.linspace(0,1,len(dense)), np.linspace(0,1,len(radii)), radii)
    return (d <= radii[i]).reshape(shape)


def prepare_sample(record, transform=(512,512)):
    image = read_gray(record["image"])
    transform = transform if isinstance(transform, Resize) else Resize(image.shape, tuple(transform))
    polyline = np.asarray(record["polyline"], float)
    mask = read_gray(record["mask"]) > 0 if "mask" in record else tube(image.shape, polyline, record["radius_px"])
    if "other" in record:
        other = read_gray(record["other"]) > 0
    else:
        other = np.zeros(image.shape, bool)
        for points, radius in record.get("other_tubes", []):
            other |= tube(image.shape, points, radius)
    if image.shape != mask.shape or image.shape != other.shape or image.shape != transform.original:
        raise ValueError("image and mask geometry mismatch")
    return Sample(np.repeat(transform.array(image, 1)[None],3,axis=0), transform.array(mask, 0),
                  transform.array(other, 0), transform.forward(polyline), transform.forward(record["tips"]),
                  transform, record)


def make_records(domain, seed, groups=8):
    if domain not in {"clip", "coronary"} or groups < 2:
        raise ValueError("use clip/coronary and at least two groups")
    rng = np.random.default_rng(seed)
    shape = (56,80)
    x = np.linspace(8,71,55)
    out = []
    for i in range(groups):
        p = np.c_[x, 21 + rng.uniform(-1,1) + (2 if domain=="clip" else 5)*np.sin(x/21+i/7)]
        q = np.c_[x, 42 + 2*np.cos(x/17+i/8)]
        r1 = 2.5 + .6*np.cos(x/12 + i)
        r2 = 1.9 + .2*np.sin(x/12)
        masks = [tube(shape,p,r1),tube(shape,q,r2)]
        image = np.clip(.23 + rng.normal(0,.018,shape) + (.58 if domain=="clip" else -.16)*masks[0] +
                        (.42 if domain=="clip" else -.09)*masks[1],0,1)
        for j, points in enumerate((p,q)):
            out.append(dict(image=image, mask=masks[j], other=masks[1-j], polyline=points,
                            tips=points[[0,-1]], group_id=f"{domain}-{i:03d}",image_id=f"{domain}-{i:03d}",
                            object_id=str(j), split="train" if i < max(1,int(.8*groups)) else "test",
                            label_source=f"synthetic-{domain}-v1", seed=seed, spacing_mm_xy=None))
    validate_groups(out)
    return out


def clip_manifest(csv_path, image_dir, split_path, out, widths):
    """Adapt public CLiP annotations using an externally supplied image→group/split map."""
    mapping = json.loads(Path(split_path).read_text(encoding="utf-8"))
    grouped = {}
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            uid = row["StudyInstanceUID"]
            label = (row.get("label") or row["Label"]).split()[0]
            points = ast.literal_eval(row["data"])
            if label in widths and len(points) >= 2 and uid in mapping:
                grouped.setdefault(uid,[]).append((points,float(widths[label])/2,label))
    records=[]
    for uid, tubes in grouped.items():
        for i,(points,r,label) in enumerate(tubes):
            image_path = (Path(image_dir)/f"{uid}.jpg").resolve()
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            records.append(dict(**mapping[uid], image=str(image_path), image_id=uid, object_id=str(i),
                                polyline=points, tips=[points[0],points[-1]], radius_px=r,
                                other_tubes=[(p,v) for j,(p,v,_) in enumerate(tubes) if j!=i],
                                label_source=f"CLiP polyline/{label}/proxy diameter {2*r:g}px"))
    if not records:
        raise ValueError("no usable CLiP annotations matched the supplied split and widths")
    validate_groups(records)
    Path(out).write_text(json.dumps(records,indent=2),encoding="utf-8")
