from copy import deepcopy

import pytest

from nnunetv2.phase3.cli import load_preset
from nnunetv2.phase3.config import config_digest, resolve_config
from nnunetv2.phase3.planning import quarter_skip_stage


def test_v1_digest_and_v2_modes():
    old = load_preset("full_gdl")
    assert config_digest(old) == "75e80dce69188c144681ff1c9414c3b45a2fb16f141953075201945338669792"
    assert (old.prior_kind, old.prior_init) == ("swin", "ssl")
    dino = load_preset("dino_full_gdl")
    assert (dino.prior_kind, dino.prior_init) == ("3dino", "ssl")
    raw = dino.to_dict()
    cat = deepcopy(raw)
    cat["fusion"]["mode"] = "concat"
    assert config_digest(resolve_config(cat)) != config_digest(dino)
    random = load_preset("dino_random_full_gdl").to_dict()
    random["prior"]["init"] = "ssl"
    assert random == raw
    for field in ("alpha_init", "gate", "pre_projection"):
        bad = deepcopy(raw)
        bad["fusion"][field] = False
        with pytest.raises(ValueError, match=field):
            resolve_config(bad)
    for mode in ("quarter_residual", "none"):
        bad = deepcopy(raw)
        bad["fusion"]["mode"] = mode
        with pytest.raises(ValueError, match="fusion"):
            resolve_config(bad)


def test_quarter_skip_is_unique_non_bottleneck():
    channels = [32, 64, 128, 256, 320]
    assert quarter_skip_stage({"strides": [[1]*3] + [[2]*3]*4,
                               "features_per_stage": channels}) == (2, 128)
    for strides in ([[1]*3, [2]*3, [2]*3, [1]*3, [2]*3],
                    [[1]*3, [2]*3, [2, 1, 2], [2]*3, [2]*3],
                    [[1]*3, [1]*3, [1]*3, [2]*3, [2]*3]):
        with pytest.raises(ValueError, match="unique"):
            quarter_skip_stage({"strides": strides, "features_per_stage": channels})
