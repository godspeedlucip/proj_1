"""Launch the 400_6 residual experiment directly from a checkout."""
import os
from pathlib import Path
import sys


def main():
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    # Use the project's installed packages when launched inside the research workspace.
    packages = repo.parent.parent / "model_outputs/models/phase2_nnunet/deps"
    if repo.parent.name == "model_networks" and packages.is_dir():
        sys.path.insert(1, str(packages))
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from marker_refine.cli import main as run
    argv = sys.argv[1:]
    run(argv[1:] if argv[:1] == ["marker4006"] else argv)


if __name__ == "__main__":
    main()
