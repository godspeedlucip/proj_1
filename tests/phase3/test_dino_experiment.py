import csv
import json
from hashlib import sha256

import pytest

from nnunetv2.phase3.config import config_digest
from nnunetv2.phase3.dino_experiment import compare, make_arm_configs


def test_arm_configs_share_training_budget_and_keep_e_v1():
    configs = make_arm_configs(patch=(96, 96, 96), batch_size=1, seed=11, spacing=(.2, .2, .2))
    assert set(configs) == {"A", "B", "C", "D", "D-cat", "E"}
    assert [configs[k].prior_kind for k in configs] == ["none", "swin", "3dino", "3dino", "3dino", "swin"]
    assert all(config.training == configs["D"].training and config.cnn == configs["D"].cnn
               and config.tubular == configs["D"].tubular
               and config.projection == configs["D"].projection for config in configs.values())
    assert configs["E"].swin.enabled and configs["E"].fusion.bottleneck_enabled
    assert configs["D-cat"].fusion.mode == "concat" and configs["C"].prior_init == "random"
    assert configs["D"].training.max_optimizer_steps == 17500


def test_compare_preserves_missing_hd95_and_equal_source_weight(tmp_path):
    configs = make_arm_configs(patch=(96, 96, 96), batch_size=1, seed=17, spacing=(.2, .2, .2))
    digest = lambda token: sha256(token.encode()).hexdigest()
    for arm, config in configs.items():
        root = tmp_path / arm
        root.mkdir()
        provenance = {"source_fold": 0, "split_name": "test", "manifest_digest": digest("cohort"),
                      "split_digest": digest("split"), "stats_digest": digest("stats"),
                      "projection_sources": dict.fromkeys("abc", "ideal_mask"),
                      "case_groups": dict(a="g1", b="g1", c="g2"),
                      "image_sha256": {k: digest(f"{k}-image") for k in "abc"},
                      "label_sha256": {k: digest(f"{k}-label") for k in "abc"},
                      "target_semantics": "stent_struts", "precision": "native", "config": config.to_dict(),
                      "config_digest": config_digest(config), "checkpoint_config_digest": config_digest(config),
                      "checkpoint_sha256": digest(arm),
                      "checkpoint_name": "checkpoint_best.pth"}
        (root / "summary.json").write_text(json.dumps({"skeleton_tolerance_mm": .2, "provenance": provenance}))
        rows = [dict(case_id=name, group_id=group, dice=.8 if arm == "D" else val,
                     skeleton_recall=.8 if arm == "D" else val, skeleton_precision=.5,
                     false_positive_mm3=.1, hd95_mm=1 if name != "c" else None,
                     missed_detection=False)
                for name, group, val in (("a", "g1", .1), ("b", "g1", .3), ("c", "g2", .7))]
        with (root / "metrics_per_case.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = compare(tmp_path)
    d_e = result["pairs"]["D-E"]
    assert d_e["group_equal_mean"]["delta_dice"] == pytest.approx(.35)
    assert d_e["cases"][2]["delta_hd95_mm"] is None
    assert d_e["valid_groups"]["delta_hd95_mm"] == 1
    assert result["metric_criteria_met"]
    assert result["skeleton_tolerance_mm"] == .2
    summary = tmp_path / "E" / "summary.json"
    raw = json.loads(summary.read_text())
    raw["skeleton_tolerance_mm"] = .3
    summary.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="tolerance"):
        compare(tmp_path)
    raw["skeleton_tolerance_mm"] = .2
    raw["provenance"]["config"] = configs["D"].to_dict()
    raw["provenance"]["config_digest"] = config_digest(configs["D"])
    raw["provenance"]["checkpoint_config_digest"] = config_digest(configs["D"])
    summary.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="arm E"):
        compare(tmp_path)
    raw["provenance"]["config"] = configs["E"].to_dict()
    raw["provenance"]["config_digest"] = config_digest(configs["E"])
    raw["provenance"]["checkpoint_config_digest"] = config_digest(configs["E"])
    del raw["provenance"]["stats_digest"]
    summary.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="incomplete provenance"):
        compare(tmp_path)
