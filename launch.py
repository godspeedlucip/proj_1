"""Standalone entry point for the 400_6 ground-truth marker experiment."""
import os
import sys

def main():
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from marker_depth import ROOT
    args = sys.argv[1:]
    if args[:1] == ["marker_depth"]:
        args = args[1:]
    if args[:1] == ["test"]:
        os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
        import pytest
        return pytest.main(["-q", "-p", "no:cacheprovider", str(ROOT / "tests"), *args[1:]])
    from marker_depth.cli import main as run
    return run(args)

if __name__ == "__main__":
    sys.exit(main())
