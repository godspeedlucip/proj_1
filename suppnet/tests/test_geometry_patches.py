import numpy as np
import pytest
from suppnet.centerline import trace_centerline
from suppnet.geometry import build_cpr, stitch
from suppnet.patches import plan_patches


@pytest.mark.parametrize("lesion,expected", [((60,84),[(0,96),(48,144)]), ((80,140),[(44,140),(80,176)]),
                                             ((60,108),[(12,108),(60,156)]), ((80,176),[(80,176)])])
def test_patch_rules(lesion, expected):
    windows = plan_patches(192, [lesion])
    assert all(pair in [(w.start,w.stop) for w in windows] for pair in expected)
    assert np.bincount(np.concatenate([np.arange(w.start, w.stop) for w in windows]), minlength=192).min() >= 1


def test_short_and_multiples():
    with pytest.raises(ValueError, match="96"):
        plan_patches(95, [])
    assert any(w.rule == "diffuse" for w in plan_patches(241, [(32,66),(99,202)]))


def test_fmm_and_cpr_fractional_roundtrip():
    x, y = np.meshgrid(np.arange(128), np.arange(180))
    image = np.exp(-((x-60)/3)**2)
    path = trace_centerline(image, [[60, 10], [60, 80], [60, 155]], {})
    assert np.abs(path[:, 0] - 60).max() <= .25
    s = build_cpr(path, {})
    assert s.xy.shape[1:] == (63, 2)
    rows = np.arange(len(s.xy))
    cols = np.full(len(rows), 30.25)
    xy = s.to_image(rows, cols)
    assert np.max(np.linalg.norm(s.project(xy) - np.c_[rows, cols], axis=1)) <= .25
    windows = plan_patches(len(rows), [])
    out = stitch([(np.tile([21.25, 40.75], (96,1))) for _ in windows], windows, len(rows))
    assert np.allclose(out, [21.25, 40.75])
    with pytest.raises(ValueError, match="control"):
        trace_centerline(image, [[60, 10], [999, 4]], {})


def test_touching_border_has_invalid_samples():
    s = build_cpr([[1, 1], [1, 120]], {})
    valid = s.valid((128, 128))
    assert valid[:, 31].all() and not valid.all()
