import numpy as np
from centerline_diameters.evaluate import metrics, summarize_noc


def test_metrics_empty_and_tolerance():
    a = np.zeros((9, 9), bool)
    b = a.copy()
    assert metrics(a, b)["dice"] == 1
    a[4, 4] = True
    assert metrics(a, b)["hd"] is None
    b[4, 5] = True
    m = metrics(a, b)
    assert (m["dice"], m["soft_dice"], m["hd"]) == (0, 1, 1)
    assert summarize_noc([dict(clicks=2, **m)], 4)["dice_0.85"]["reached"] is False
