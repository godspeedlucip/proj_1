import numpy as np
import torch
from suppnet.landmarks import StackedHourglass, build_ll_targets, decode_landmarks, ll_loss, ll_lr


def test_formula_heatmaps_peaks_and_schedule():
    assert abs(ll_loss(torch.tensor(.5), torch.tensor(.2), torch.tensor(.7)).item()-.0225) < 1e-6
    h, w = build_ll_targets([[(12, 20), (14, 205)], []], None)
    assert h.shape == w.shape == (2, 256, 256) and not h[1].any()
    assert np.allclose(decode_landmarks(h, None, {})["main"], [[12, 20], [14, 205]])
    h[0, 205] = 0
    assert decode_landmarks(h[:, :90], None, {})["needs_manual"]
    assert np.allclose([ll_lr(e, .01) for e in [0, 10, 20]], [.01,.009,.0081])
    assert StackedHourglass(4)(torch.zeros(1, 1, 64, 64)).shape == (1,2,64,64)
