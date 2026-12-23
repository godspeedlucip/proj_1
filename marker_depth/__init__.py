"""Continuous full-frame 400_6 path-length prediction, independent of the old ROI pipeline."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
# Put the two source distributions ahead of global editable installs.
for directory in (PROJECT / "model_outputs/models/phase2_nnunet/deps", ROOT / "nnUNet", ROOT):
    if directory.is_dir():
        sys.path.insert(0, str(directory))


def _check_cached_packages():
    # sys.path precedence alone cannot displace a previously imported package.
    expected = {"nnunetv2": ROOT / "nnUNet/nnunetv2",
                "dynamic_network_architectures": ROOT / "dynamic_network_architectures"}
    for name, module in list(sys.modules.items()):
        directory = expected.get(name.partition(".")[0])
        if directory is None or module is None:
            continue
        origin = getattr(module, "__file__", None)
        if not origin or not Path(origin).resolve().is_relative_to(directory):
            raise ImportError(f"{name} already loaded from {origin}. Start a fresh process via {ROOT / 'launch.py'}.")


_check_cached_packages()
