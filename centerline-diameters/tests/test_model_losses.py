import torch
from centerline_diameters.model import HRNet18s, feedback
from centerline_diameters.losses import compute_losses


def test_three_heads_feedback_and_gradients():
    net = HRNet18s(width=4, blocks=1)
    x = torch.rand(2, 3, 31, 41)
    c = torch.zeros(2, 4, 31, 41)
    first = net(x, c)
    assert [v.shape for v in first] == [(2, 33, 31, 41), (2, 1, 31, 41), (2, 1, 31, 41)]
    changed = feedback(first).clone()
    changed[1] = 0
    both = net(x, c, changed)
    net.eval()
    with torch.no_grad():
        assert torch.allclose(net(x, c, changed)[0][0], net(x[:1], c[:1], changed[:1])[0][0], atol=1e-5)
    for v in both:
        v.retain_grad()
    loss = compute_losses(both, dict(index=torch.zeros(2, 33, dtype=torch.long),
                                      distance=torch.ones_like(both[1]), mask=torch.ones_like(both[2])))
    loss["total"].backward()
    assert all(v.grad.abs().sum() > 0 for v in both)


def test_manual_loss():
    p = torch.zeros(1, 33, 2, 2)
    d = torch.full((1, 1, 2, 2), 2.)
    loss = compute_losses((p, d, d), dict(index=torch.zeros(1, 33, dtype=torch.long),
                                         distance=d + 1, mask=torch.ones_like(d)))
    assert abs(loss["centerline"].item() - 1.386294) < 1e-6
    assert loss["distance"].item() == 1
