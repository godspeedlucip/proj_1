"""Process-local checks for the pinned Phase 3 source and environment."""

from __future__ import annotations

from pathlib import Path
import sys


def verify_runtime(expected_root: Path, *, require_monai: bool = True) -> dict:
    """Fail early when another installed nnunetv2 shadows this source tree."""
    import nnunetv2

    root = Path(expected_root).resolve()
    package_file = Path(nnunetv2.__file__).resolve()
    if package_file.parent.parent != root:
        raise RuntimeError(f"nnunetv2 import root mismatch: {package_file} is outside {root}")
    import nnunetv2.paths as paths

    paths_file = Path(paths.__file__).resolve()
    if paths_file.parent.parent != root:
        raise RuntimeError(f"nnunetv2.paths import root mismatch: {paths_file} is outside {root}")
    import numpy
    import torch
    if require_monai:
        import monai

    return {
        "python": sys.version.split()[0],
        "python_executable": str(Path(sys.executable).resolve()),
        "package_file": str(package_file),
        "paths_file": str(paths_file),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "monai": monai.__version__ if require_monai else None,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def load_3dino_modules():
    """Import only the trusted local upstream checkout; never download at runtime."""
    from importlib import import_module
    import os
    import subprocess

    from .config import DINO_COMMIT

    source = os.environ.get("PHASE3_3DINO_SOURCE")
    if not source:
        raise RuntimeError("Set PHASE3_3DINO_SOURCE to the local pinned AICONSlab/3DINO checkout")
    root = Path(source).resolve()
    if not (root / "dinov2" / "__init__.py").is_file():
        raise RuntimeError(f"Invalid 3DINO source checkout: {root}")
    try:
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        clean = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "dinov2"],
                               check=False).returncode == 0
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot verify 3DINO source revision at {root}") from exc
    if sha != DINO_COMMIT or not clean:
        raise RuntimeError(f"Expected unmodified 3DINO source revision {DINO_COMMIT}, found {sha}")
    names = ("dinov2.models.vision_transformer", "dinov2.eval.segmentation_3d.vit_adapter",
             "dinov2.eval.segmentation_3d.adapter_modules")
    sys.path.insert(0, str(root))
    try:
        modules = tuple(import_module(name) for name in names)
    finally:
        sys.path.remove(str(root))
    if any(not Path(module.__file__).resolve().is_relative_to(root / "dinov2") for module in modules):
        raise RuntimeError("A different dinov2 installation shadows PHASE3_3DINO_SOURCE")
    return modules
