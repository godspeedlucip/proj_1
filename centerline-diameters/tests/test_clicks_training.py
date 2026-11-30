import numpy as np
from centerline_diameters.clicks import encode_clicks, sample_training_click
from centerline_diameters.train import learning_rate


def test_click_direction_and_width_readings():
    mask = np.zeros((60, 70), bool)
    mask[15:26, 6:61] = True
    gt = dict(points=np.array([[10, 20], [55, 20]]), mask=mask)
    assert sample_training_click(dict(points=[[10, 20], [65, 38]], mask=mask), gt, {})[0] == 3
    assert sample_training_click(dict(points=[[30, 20], [50, 20]], mask=mask), gt, {})[0] == 2
    pred = mask.copy()
    pred[12:15, 7:60] = True
    pred[23:26, 7:60] = False
    d = np.zeros(mask.shape)
    d[22,21], d[13,22] = 12., 9.
    p = dict(points=gt["points"], mask=pred, distance=d)
    assert sample_training_click(p, gt, {"width_region": "inside"}) == (3, 21., 22.)
    assert sample_training_click(p, gt, {"width_region": "outside"}) == (3, 22., 13.)
    maps = encode_clicks([(0, 1., 2.), (1, 7., 8.)], mask.shape)
    assert maps[0, 2, 1] == maps[1, 8, 7] == 1 and not maps[2:].any()


def test_schedule_counts_backwards_from_end():
    cfg = dict(steps=100, lr=.001)
    assert np.allclose([learning_rate(i, 3, cfg) for i in [39, 40, 69, 70, 99]], [.001, .0001, .0001, .00001, .00001])
