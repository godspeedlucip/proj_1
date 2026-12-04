"""Create matched A/B/C configs and report paired GLCP effects on the locked test split."""

import argparse
import json
from math import isclose
from pathlib import Path

from .cli import load_preset
from .config import resolve_config
from .dino_experiment import load_matched_tables, summarize_pair
from .provenance import file_sha256


ARMS = ("A", "B", "C")
METRICS = ("dice", "skeleton_recall", "skeleton_precision")
SKELETON_TOLERANCE_MM = 0.4


def make_arm_configs(*, patch, batch_size, seed, spacing, steps=10000, foreground_probability=0.33):
    overrides = {
        "cnn": {"patch_size": list(patch), "batch_size": batch_size},
        "seed": seed, "normalization": {"spacing_mm": list(spacing)},
        "training": {"max_optimizer_steps": steps, "foreground_probability": foreground_probability},
    }
    tubular = load_preset("dino_full_gdl", overrides=overrides)
    plain = tubular.to_dict()
    plain["tubular"]["enabled"] = False
    return {"A": resolve_config(plain), "B": tubular,
            "C": load_preset("dino_glcp_full_gdl", overrides=overrides)}


def _weight_identity(model_dirs, summaries):
    import torch

    identities = []
    for arm, directory in zip(ARMS, model_dirs, strict=True):
        provenance = summaries[arm]["provenance"]
        checkpoint = directory / "fold_0" / provenance["checkpoint_name"]
        if file_sha256(checkpoint) != provenance["checkpoint_sha256"]:
            raise ValueError(f"Formal arm {arm} checkpoint differs from the evaluated file")
        state = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)["phase3_state"]
        load_report = state.get("prior_load_report")
        if not load_report or load_report.get("kind") != "3dino":
            raise ValueError(f"Formal arm {arm} lacks the 3DINO initialization report")
        identities.append({"sha256": load_report["sha256"], "source": load_report["source"]})
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("Formal arms must use the same 3DINO weight artifact")
    return identities[0]


def compare(metrics_root, model_dirs):
    tables, summaries, configs, tolerance, cohort = load_matched_tables(
        metrics_root, ARMS, METRICS, required_tolerance=SKELETON_TOLERANCE_MM,
    )
    reference = configs["B"]
    expected = make_arm_configs(patch=reference.cnn.patch_size, batch_size=reference.cnn.batch_size,
                                seed=reference.seed, spacing=reference.normalization.spacing_mm,
                                steps=reference.training.max_optimizer_steps,
                                foreground_probability=reference.training.foreground_probability)
    for arm in ARMS:
        if configs[arm].to_dict() != expected[arm].to_dict():
            raise ValueError(f"Formal arm {arm} does not match the locked GLCP recipe")
    pairs = {f"{arm}-{base}": summarize_pair(tables, base, arm, METRICS)
             for base, arm in (("A", "B"), ("A", "C"), ("B", "C"))}
    effect = pairs["C-B"]["group_equal_mean"]
    dice, recall, precision = (effect[f"delta_{metric}"] for metric in METRICS)
    within_tolerance = all(value is not None and (value >= -0.005 or isclose(value, -0.005, abs_tol=1e-12))
                           for value in (dice, precision))
    return {"schema_version": "phase3_glcp_pairs_v1", "skeleton_tolerance_mm": tolerance,
            "cohort": cohort, "arms": summaries, "pairs": pairs, "weights": _weight_identity(model_dirs, summaries),
            "metric_criteria_met": within_tolerance and recall is not None and recall > 0,
            "replacement_requires_separate_hardware_budget_check": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    configs = commands.add_parser("configs")
    configs.add_argument("--patch", nargs=3, type=int, required=True)
    configs.add_argument("--batch-size", type=int, required=True)
    configs.add_argument("--spacing-mm", nargs=3, type=float, required=True)
    configs.add_argument("--seed", type=int, required=True)
    configs.add_argument("--steps", type=int, default=10000)
    configs.add_argument("--foreground-probability", type=float, default=0.33)
    configs.add_argument("--output", type=Path, required=True)
    paired = commands.add_parser("compare")
    paired.add_argument("--metrics-root", type=Path, required=True)
    paired.add_argument("--model-dirs", nargs=3, type=Path, required=True, metavar=("A", "B", "C"))
    paired.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "configs":
        arms = make_arm_configs(patch=args.patch, batch_size=args.batch_size, seed=args.seed,
                                spacing=args.spacing_mm, steps=args.steps,
                                foreground_probability=args.foreground_probability)
        args.output.mkdir(parents=True, exist_ok=False)
        for arm, config in arms.items():
            (args.output / f"{arm}.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    else:
        report = compare(args.metrics_root, args.model_dirs)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
