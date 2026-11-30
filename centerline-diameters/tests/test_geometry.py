import numpy as np
import torch
from centerline_diameters.geometry import build_targets, decode_landmarks, restore_mask


def test_reversal_and_variable_width_near_edge():
    y, x = np.mgrid[:40, :48]
    mask = (x >= 1) & (x < 44) & (abs(y - 5) <= np.where(x < 24, 2, 4))
    points = [[1, 5], [43, 5]]
    f = build_targets(mask, points, points)
    b = build_targets(mask, points, points[::-1])
    assert f["heatmaps"].shape == (33, 40, 48)
    assert np.all(f["heatmaps"].sum((1, 2)) == 1)
    assert np.allclose(f["points"], b["points"][::-1])
    m = restore_mask(f["points"], f["distance"][0])
    assert abs(m[:, 12].sum() - 5) <= 1
    assert abs(m[:, 35].sum() - 9) <= 1
    assert not m[20:].any()


def test_spatial_expectation():
    logits = torch.full((1, 33, 4, 14), -100.)
    logits[:, :, 2, 10] = 0
    logits[:, :, 2, 11] = np.log(3)
    assert torch.allclose(decode_landmarks(logits), torch.tensor([10.75, 2.]).expand(1, 33, 2))
