from dataclasses import fields

import pytest
import torch

from nnunetv2.phase3.glcp_targets import build_glcp_targets


def targets(label, prediction, spacing=(0.2, 0.2, 0.2)):
    fg = prediction.float()
    logits = torch.cat((1 - fg, fg), dim=1)
    return build_glcp_targets(logits, label, spacing, endpoint_match_mm=1.0,
                              endpoint_margin_mm=1.0, cluster_radius_mm=1.6, window_side_mm=3.2)


def rod():
    label = torch.zeros((1, 1, 32, 32, 32), dtype=torch.uint8)
    label[0, 0, 16, 16, 6:26] = 1
    return label


def test_edm_symmetric_interior_break():
    label = rod()
    prediction = label.clone()
    prediction[0, 0, 16, 16, 15:17] = 0
    observed = targets(label, prediction)
    assert observed.discontinuity[0, 0, 16, 16, 15:17].all()
    assert observed.skeleton[0, 0, 16, 16, 15:17].all()
    assert not observed.initial_skeleton[0, 0, 16, 16, 15:17].any()
    assert not targets(label, label).discontinuity.any()


def test_loop_border_ignore_empty_and_anisotropic():
    label = torch.zeros_like(rod())
    label[0, 0, 16, (8, 23), 8:24] = 1
    label[0, 0, 16, 8:24, (8, 23)] = 1
    prediction = label.clone()
    prediction[0, 0, 16, 8, 15:17] = 0
    assert not targets(label, label).discontinuity.any()
    assert targets(label, prediction).discontinuity[0, 0, 16, 8, 15:17].all()

    label.zero_()
    label[0, 0, 16, 16, :] = 1
    assert not targets(label, torch.zeros_like(label)).discontinuity.any()
    assert not targets(torch.zeros_like(label), rod()).discontinuity.any()

    label.zero_()
    label[0, 0, 16, 16, 6:26] = 1
    label[0, 0, 16, 15, :] = 2
    observed = targets(label, torch.zeros_like(label))
    assert not observed.discontinuity.any()
    assert observed.skeleton.any()
    assert not observed.valid[0, 0, 16, 15].any()


@pytest.mark.parametrize(("spacing", "size"), [
    ((0.2, 0.4, 0.8), (16, 8, 4)),
    ((0.64, 1.28, 4.0), (5, 3, 1)),
])
def test_anisotropic_half_open_window(spacing, size):
    label = torch.zeros((1, 1, 28, 32, 40), dtype=torch.uint8)
    label[0, 0, 13, 15, 19] = 1
    label[0, 0, 13, 15, 20] = 2 if spacing[2] > 1 else 0
    observed = targets(label, torch.zeros_like(label), spacing)
    box = tuple(slice(center - width // 2, center - width // 2 + width)
                for center, width in zip((13, 15, 19), size))
    expected = torch.zeros_like(label, dtype=torch.bool)
    expected[(0, 0, *box)] = True
    assert torch.equal(observed.discontinuity, expected)


def test_glcp_clips_window_and_excludes_ignore():
    label = torch.zeros_like(rod())
    label[0, 0, 16, 16, 5] = 1
    label[0, 0, 16, 16, 11] = 2
    result = targets(label, torch.zeros_like(label))
    assert result.discontinuity[0, 0, 16, 16, :11].all()
    assert not result.discontinuity[0, 0, 16, 16, 11]
    assert result.discontinuity[0, 0, 16, 16, 12]
    assert not result.discontinuity[0, 0, 16, 16, 13:].any()


def test_edm_repeat_returns_equal_boolean_targets():
    label = rod()
    prediction = label.clone()
    prediction[0, 0, 16, 16, 15:17] = 0
    first = targets(label, prediction)
    second = targets(label, prediction)
    for field in fields(first):
        current = getattr(first, field.name)
        assert current.dtype == torch.bool
        assert current.shape == label.shape and current.device == label.device
        assert not (current & ~first.valid).any()
        assert torch.equal(current, getattr(second, field.name))
