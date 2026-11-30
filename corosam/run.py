"""Run the official CoroSAM entry points from a checked, external checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PIN = "a4cb222dcebb3b0750658494a3ad5b6c01068434"
WEIGHTS = {
    "checkpoints/CoroSAM/CoroSAM_Final_Training.pt": "f7d9eefb09be58b62e336302581c2c1625440df40b77bc9e6e9ac77e70e26d94",
    "checkpoints/Pretrained/lite_medsam.pth": "79d8c9dca6db4d69d3f905579e5250af05e859fff9c1f543e89a513c3028ce76",
}


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for x in iter(lambda: f.read(1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def validate(root):
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN:
        raise ValueError(f"expected {PIN}, found {head}")
    tracked = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
    if tracked.strip():
        raise ValueError("upstream tracked files have local modifications")


def check_weights(root, key):
    path = root / key
    if digest(path) != WEIGHTS[key]:
        raise ValueError(f"SHA-256 mismatch for {key}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--action", default="test", choices=["test", "train", "audit"])
    p.add_argument("--config", type=Path)
    p.add_argument("--threads", default=4, type=int)
    a = p.parse_args()
    root = a.upstream.resolve(strict=True)
    validate(root)
    if a.action in {"test", "audit"}:
        check_weights(root, next(iter(WEIGHTS)))
    if a.action in {"train", "audit"}:
        check_weights(root, list(WEIGHTS)[1])
    env = dict(os.environ)
    inherited = [str(Path(q).resolve()) for q in env.get("PYTHONPATH", "").split(os.pathsep) if q]
    env["PYTHONPATH"] = os.pathsep.join([str(root), *inherited])
    env["OMP_NUM_THREADS"] = str(a.threads)
    env["MKL_NUM_THREADS"] = str(a.threads)
    env.setdefault("MPLBACKEND", "Agg")
    if a.action == "audit":
        cmd = [sys.executable, str(Path(__file__).with_name("audit_model.py"))]
    else:
        if a.config is None:
            p.error("test/train requires --config")
        config = a.config.resolve(strict=True)
        import yaml
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        yaml_key = "checkpoint" if a.action == "test" else "initial_checkpoint"
        expected = root / list(WEIGHTS)[0 if a.action == "test" else 1]
        actual = (root / cfg[yaml_key]).resolve()
        if actual != expected.resolve():
            p.error(f"{yaml_key} must point to the verified weight {expected}")
        script = "testing/test.py" if a.action == "test" else "training/train.py"
        cmd = [sys.executable, str(root / script), "--config", str(config)]
    print(json.dumps(dict(upstream=PIN,action=a.action,command=cmd,threads=a.threads)),flush=True)
    subprocess.run(cmd, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
