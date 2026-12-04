import os

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nnunetv2.phase3 import dino_prior


def test_sampling_axes_identity_and_unit_offsets():
    axes = [torch.arange(n, dtype=torch.float32) for n in (3, 5, 7)]
    d, h, w = torch.meshgrid(*axes, indexing="ij")
    values = 100*d + 10*h + w
    locations = torch.stack(((h + .5)/5, (d + .5)/3, (w + .5)/7), dim=-1)
    def sample(coords):
        return dino_prior.sample_hdw(
            lambda _v, _shapes, grid, _a: F.grid_sample(
                values[None, None], 2*grid[None] - 1, align_corners=False)[0, 0],
            None, None, coords, None)
    torch.testing.assert_close(sample(locations), values, atol=1e-4, rtol=0)
    for delta, expected in (([0, 1/3, 0], 235), ([1/5, 0, 0], 145), ([0, 0, 1/7], 136)):
        assert sample(locations + torch.tensor(delta))[1, 3, 5].item() == pytest.approx(expected)


class TinyAdapter(nn.Module):
    def __init__(self, vit_model, input_channels):
        super().__init__()
        self.vit_model = vit_model
        self.spm = nn.Conv3d(input_channels, 1, 4, stride=4)
        self.norm = nn.BatchNorm3d(1)

    def forward(self, x):
        x = self.norm(self.spm(x))
        x = self.vit_model(x).expand(-1, 1024, -1, -1, -1)
        return (None, x, None, None)


def fake_upstream(monkeypatch):
    monkeypatch.setattr(dino_prior, "_construct_vit", lambda: nn.Conv3d(1, 1, 1))
    monkeypatch.setattr(dino_prior, "_construct_adapter", lambda vit: TinyAdapter(vit, input_channels=1))


def test_freezes_only_vit_and_extracts_f2(monkeypatch):
    fake_upstream(monkeypatch)
    prior = dino_prior.DinoPriorEncoder(17).train()
    assert prior.adapter.training and not prior.vit_model.training
    assert prior.vit_model is prior.adapter.vit_model
    assert [k for k in prior.state_dict() if "vit_model" in k] == [
        "adapter.vit_model.weight", "adapter.vit_model.bias"]
    f2 = prior(torch.rand(1, 1, 32, 64, 96))[4]
    assert f2.shape == (1, 1024, 8, 16, 24)
    f2[:, 0].square().mean().backward()
    assert prior.adapter.spm.weight.grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in prior.vit_model.parameters())
    prior.eval()
    assert not prior.adapter.training


@pytest.mark.gpu
def test_dino_real_adapter_f2():
    if os.getenv("PHASE3_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("Set PHASE3_GPU_TESTS=1 on a CUDA system")
    if not os.getenv("PHASE3_3DINO_SOURCE"):
        pytest.skip("Set PHASE3_3DINO_SOURCE to the pinned upstream checkout")
    prior = dino_prior.DinoPriorEncoder(17).cuda().eval()
    view = torch.rand(1, 1, 32, 64, 96, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        levels = prior.adapter(view)
        assert len(levels) == 4
        assert [v.shape[2:] for v in levels] == [(16, 32, 48), (8, 16, 24), (4, 8, 12), (2, 4, 6)]
        torch.testing.assert_close(prior(view)[4], levels[1])
        assert levels[1].isfinite().all()
