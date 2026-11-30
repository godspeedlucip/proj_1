import numpy as np
import torch
from suppnet.labels import make_labels
from suppnet.decode import expectation
from suppnet.model import SuPPNet
from suppnet.losses import compute_ss_losses, ss_lr
from suppnet.augment import augment_centerline


def test_probability_mass_and_fractional_decode():
    coords = np.array([[30.25, 40.75], [29.5, 43], [28.75, 45.25], [0.25, 62], [40, 30]])
    t = make_labels(coords)
    assert np.flatnonzero(t["boundary"][0,0]).tolist() == list(range(28,34))
    assert np.allclose(t["boundary"][:, :4].sum(-1), 1)
    assert np.allclose(expectation(torch.from_numpy(t["boundary"]), logits=False).numpy()[:, :3].T, coords[:3])
    assert not t["valid"][-1]


def test_four_heads_losses_and_gradient():
    net = SuPPNet(8)
    p, b = net(torch.rand(1,1,96,63))
    assert [t.shape for t in p] == [(1,1,96,63)]*4
    assert [t.shape for t in b] == [(1,2,96,63)]*4
    t = {k:torch.from_numpy(v)[None] for k,v in make_labels(np.tile([25.25, 38.75], (96,1))).items()}
    losses = compute_ss_losses(p,b,t,{})
    assert torch.allclose(losses["total"], .9*losses["ce"]+.1*losses["dice"]+2*losses["focal"]+losses["smooth_l1"])
    for v in [*p,*b]:
        v.retain_grad()
    losses["total"].backward()
    assert all(v.grad.abs().sum() > 0 for v in [*p,*b])
    assert np.allclose([ss_lr(0, 20, {}),ss_lr(19,20,{})],[1e-4,1e-6])


def test_four_logged_perturbations():
    coords, moves = augment_centerline([[10,10],[10,60],[10,100]], np.random.default_rng(3))
    assert coords.shape == (4,2)
    assert np.all(np.abs(moves).sum(1) == 5)
