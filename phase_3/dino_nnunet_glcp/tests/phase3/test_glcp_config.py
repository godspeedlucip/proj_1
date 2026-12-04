import json

import pytest

from nnunetv2.phase3.cli import PRESET_DIR, load_preset
from nnunetv2.phase3.config import PRIOR_SPECS, config_digest, resolve_config


def test_new_preset_replaces_tubular():
    cfg = load_preset("dino_glcp_full_gdl")
    assert cfg.glcp_enabled and not cfg.tubular.enabled
    assert cfg.glcp.refine_channels == 8
    assert cfg.glcp.local_refinement_weight == 0.25
    raw = cfg.to_dict()
    del raw["glcp"]
    raw["tubular"]["enabled"] = True
    assert raw == load_preset("dino_full_gdl").to_dict()


@pytest.mark.parametrize(("name", "digest"), [
    ("dino_full_gdl", "7a786c1b7ea0155ea50bb8197acc55d4d8ba40fda110af2b9c41e34ca3c31ec0"),
    ("dino", "2508e70e6b47469473969a3003c1924251db2c0ea832b1e3864ebae009430a62"),
    ("dino_random_full_gdl", "1bee7745df3764040774c355e7105e36446b33786a59a362f0b242968e871a11"),
])
def test_legacy_v2_payload_and_digest(name, digest):
    cfg = load_preset(name)
    assert not cfg.glcp_enabled
    assert cfg.to_dict() == json.loads((PRESET_DIR / f"{name}.json").read_text(encoding="utf-8"))
    assert config_digest(cfg) == digest


@pytest.mark.parametrize(("section", "field", "value", "message"), [
    ("tubular", "enabled", True, "tubular"),
    ("prior", "kind", "swin", "3dino"),
    ("cnn", "num_output_channels", 3, "num_output_channels"),
    ("fusion", "mode", "concat", "dino3dra_eq2"),
    ("glcp", "refine_channels", True, "refine_channels"),
    ("glcp", "endpoint_match_mm", False, "endpoint_match_mm"),
    ("glcp", "endpoint_match_mm", 0, "endpoint_match_mm"),
    ("glcp", "endpoint_margin_mm", -1, "endpoint_margin_mm"),
    ("glcp", "local_refinement_weight", float("inf"), "local_refinement_weight"),
    ("glcp", "version", "v2", "version"),
    ("glcp", "extra_field", 1, "extra_field"),
])
def test_glcp_rejects_invalid_config(section, field, value, message):
    raw = load_preset("dino_glcp_full_gdl").to_dict()
    if section == "prior":
        raw["prior"] = dict(PRIOR_SPECS[value], kind=value, init="ssl")
    else:
        raw[section][field] = value
    with pytest.raises(ValueError, match=message):
        resolve_config(raw)


def test_glcp_is_optional_only_in_v2_and_requires_all_fields():
    glcp = load_preset("dino_glcp_full_gdl").to_dict()["glcp"]
    raw = load_preset("full_gdl").to_dict()
    assert not resolve_config(raw).glcp_enabled
    raw["glcp"] = glcp
    with pytest.raises(ValueError, match="glcp"):
        resolve_config(raw)
    raw = load_preset("dino_glcp_full_gdl").to_dict()
    del raw["glcp"]["window_side_mm"]
    with pytest.raises(ValueError, match="window_side_mm"):
        resolve_config(raw)
