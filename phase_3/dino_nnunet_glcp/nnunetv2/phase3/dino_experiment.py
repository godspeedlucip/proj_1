"""Resolve matched Phase 3 arms and summarize preregistered test-set pairs."""

import argparse
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

from .cli import load_preset
from .config import PRIOR_SPECS, config_digest, resolve_config

ARMS = ("A", "B", "C", "D", "D-cat", "E")
METRICS = ("dice", "skeleton_recall", "skeleton_precision", "hd95_mm",
           "false_positive_mm3", "skeleton_distance_mm")
PAIR_KEYS = ("source_fold", "split_name", "manifest_digest", "split_digest",
             "projection_sources", "stats_digest", "target_semantics",
             "case_groups", "image_sha256", "label_sha256", "precision")


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def make_arm_configs(*, patch, batch_size, seed, spacing, steps=17500, foreground_probability=.9):
    shared = {"seed": seed, "cnn": {"patch_size": list(patch), "batch_size": batch_size},
              "normalization": {"spacing_mm": list(spacing)},
              "training": {"max_optimizer_steps": steps, "foreground_probability": foreground_probability}}
    d = load_preset("dino_full_gdl", overrides=shared)
    raw = {arm: deepcopy(d.to_dict()) for arm in ("A", "B", "C", "D-cat")}
    raw["A"]["prior"] = dict(PRIOR_SPECS["none"], kind="none", init="none")
    raw["A"]["fusion"] = {"mode": "none", "target_stride": None}
    raw["B"]["prior"] = dict(PRIOR_SPECS["swin"], kind="swin", init="ssl")
    raw["C"]["prior"]["init"] = "random"
    raw["D-cat"]["fusion"]["mode"] = "concat"
    configs = {arm: resolve_config(config) for arm, config in raw.items()}
    configs.update(D=d, E=load_preset("full_gdl", overrides=shared))
    return {arm: configs[arm] for arm in ARMS}


def load_matched_tables(metrics_root: Path, arms, metrics, *, required_tolerance=None):
    tables, summaries, configs, tolerance, cohort = {}, {}, {}, None, None
    checkpoints = set()
    metrics_root = Path(metrics_root)
    for arm in arms:
        path = metrics_root / arm
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        provenance = summary["provenance"]
        if not all(k in provenance for k in (*PAIR_KEYS, "config", "checkpoint_sha256",
                                             "config_digest", "checkpoint_name", "checkpoint_config_digest")):
            raise ValueError(f"Formal arm {arm} has incomplete provenance")
        parameters = {k: provenance[k] for k in PAIR_KEYS}
        for key in ("manifest_digest", "split_digest", "stats_digest"):
            if not _sha256(parameters[key]):
                raise ValueError(f"Formal arm {arm} has invalid {key}")
        if parameters["precision"] not in ("native", "fp32"):
            raise ValueError(f"Formal arm {arm} has invalid prediction precision")
        if parameters["target_semantics"] not in ("stent_struts", "stent_and_markers"):
            raise ValueError(f"Formal arm {arm} has no target semantics")
        configs[arm] = config = resolve_config(provenance["config"])
        digest = config_digest(config)
        if digest != provenance["config_digest"] or digest != provenance["checkpoint_config_digest"]:
            raise ValueError(f"Formal arm {arm} checkpoint does not match its config")
        checkpoint = provenance["checkpoint_sha256"]
        if not _sha256(checkpoint) or provenance["checkpoint_name"] != "checkpoint_best.pth" or checkpoint in checkpoints:
            raise ValueError(f"Formal arm {arm} requires a distinct best checkpoint")
        checkpoints.add(checkpoint)
        tol = summary["skeleton_tolerance_mm"]
        if type(tol) not in (int, float) or not math.isfinite(tol) or tol <= 0:
            raise ValueError(f"{arm} lacks a registered positive skeleton tolerance")
        if required_tolerance is not None and tol != required_tolerance:
            raise ValueError(f"{arm} must use skeleton tolerance {required_tolerance} mm")
        if parameters["split_name"] != "test":
            raise ValueError("Use only the locked test split for final paired comparison")
        if cohort is None:
            cohort, tolerance = parameters, tol
        if parameters != cohort or tol != tolerance:
            raise ValueError(f"{arm} differs from the cohort, fold, input provenance or skeleton tolerance")
        sources = cohort["projection_sources"]
        if not isinstance(sources, dict) or not sources or len(set(sources.values())) != 1:
            raise ValueError("Evaluate ideal and predicted-mask FDK as separate cohorts")
        with (path / "metrics_per_case.csv").open(newline="", encoding="utf-8") as stream:
            tables[arm] = list(csv.DictReader(stream))
        if not tables[arm] or {row["case_id"] for row in tables[arm]} != set(sources):
            raise ValueError(f"{arm} metrics differ from the cohort's test cases")
        for key in ("image_sha256", "label_sha256"):
            hashes = parameters[key]
            if not isinstance(hashes, dict) or set(hashes) != set(sources) or not all(_sha256(v) for v in hashes.values()):
                raise ValueError(f"Formal arm {arm} must hash all original {key} files")
        case_groups = parameters["case_groups"]
        if not isinstance(case_groups, dict) or set(case_groups) != set(sources):
            raise ValueError(f"Formal arm {arm} lacks physical group identities")
        for row in tables[arm]:
            if row["group_id"] != case_groups[row["case_id"]]:
                raise ValueError(f"Formal arm {arm} metrics disagree with physical group identity")
            for metric in metrics:
                if row.get(metric) not in (None, "") and not math.isfinite(float(row[metric])):
                    raise ValueError(f"{arm} has nonfinite {metric}")
        summaries[arm] = summary
    return tables, summaries, configs, tolerance, cohort


def summarize_pair(tables, reference, arm, metrics):
    from .acquisition_run import paired_differences

    rows = paired_differences(tables[reference], tables[arm], metrics=metrics)
    keys = [f"delta_{metric}" for metric in metrics]
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group_id"], []).append(row)
    groups = {group_id: {key: _defined_mean(members, key) for key in keys}
              for group_id, members in sorted(by_group.items())}
    effects = {key: _defined_mean(groups.values(), key) for key in keys}
    return {"reference": reference, "arm": arm, "cases": rows, "groups": groups,
            "group_equal_mean": effects,
            "valid_groups": {key: sum(group[key] is not None for group in groups.values()) for key in keys},
            "valid_cases": {key: sum(row[key] is not None for row in rows) for key in keys}}


def _defined_mean(rows, key):
    defined = [row[key] for row in rows if row[key] is not None]
    return mean(defined) if defined else None


def compare(metrics_root: Path) -> dict:
    tables, summaries, configs, tolerance, cohort = load_matched_tables(metrics_root, ARMS, METRICS)
    main_arm = configs["D"]
    expected = make_arm_configs(patch=main_arm.cnn.patch_size, batch_size=main_arm.cnn.batch_size,
                                seed=main_arm.seed, spacing=main_arm.normalization.spacing_mm,
                                steps=main_arm.training.max_optimizer_steps,
                                foreground_probability=main_arm.training.foreground_probability)
    for arm, config in configs.items():
        if config.to_dict() != expected[arm].to_dict():
            raise ValueError(f"Formal arm {arm} does not match the locked A/B/C/D/D-cat/E recipe")
    pairs = {f"D-{reference}": summarize_pair(tables, reference, "D", METRICS)
             for reference in ARMS if reference != "D"}

    d_e = pairs["D-E"]["group_equal_mean"]
    dice, recall, fp = (d_e[f"delta_{key}"] for key in ("dice", "skeleton_recall", "false_positive_mm3"))
    metric_criteria_met = (dice is not None and dice > 0 and recall is not None and recall > 0
                           and fp is not None and fp <= 0)
    return {"schema_version": "phase3_dino_pairs_v1", "skeleton_tolerance_mm": tolerance, "cohort": cohort,
            "independent_sources": len(pairs["D-E"]["groups"]), "pairs": pairs, "arms": summaries,
            "metric_criteria_met": metric_criteria_met,
            "replacement_requires_separate_hardware_budget_check": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cfg = commands.add_parser("configs")
    cfg.add_argument("--patch", nargs=3, type=int, required=True)
    cfg.add_argument("--batch-size", type=int, required=True)
    cfg.add_argument("--spacing-mm", nargs=3, type=float, required=True)
    cfg.add_argument("--seed", type=int, required=True)
    cfg.add_argument("--steps", type=int, default=17500)
    cfg.add_argument("--foreground-probability", type=float, default=.9)
    cfg.add_argument("--output", type=Path, required=True)
    paired = commands.add_parser("compare")
    paired.add_argument("--metrics-root", type=Path, required=True)
    paired.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "configs":
        configs = make_arm_configs(patch=args.patch, batch_size=args.batch_size, seed=args.seed,
                                   spacing=args.spacing_mm, steps=args.steps,
                                   foreground_probability=args.foreground_probability)
        args.output.mkdir(parents=True, exist_ok=False)
        for arm, config in configs.items():
            (args.output / f"{arm}.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    else:
        report = compare(args.metrics_root)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
