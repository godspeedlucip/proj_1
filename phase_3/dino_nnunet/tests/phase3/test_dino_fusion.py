import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nnunetv2.phase3.fusion import QuarterSkipFusion


@pytest.mark.parametrize("channels", [1024, 96])
def test_quarter_fusion_matches_reference(channels):
    skip = torch.randn(2, 128, 2, 3, 4, requires_grad=True)
    prior = torch.randn(2, channels, 2, 3, 4, requires_grad=True)
    eq2 = QuarterSkipFusion(128, channels, "dino3dra_eq2")
    cat = QuarterSkipFusion(128, channels, "concat")
    cat.mix.load_state_dict(eq2.mix.state_dict())
    cat.gn_out.load_state_dict(eq2.gn_out.state_dict())
    projected = lambda p: F.conv3d(torch.cat((skip, p), dim=1), eq2.mix.weight)
    calibrated = F.group_norm(prior, 1, eq2.gn_ext.weight, eq2.gn_ext.bias)
    ref = F.gelu(F.group_norm(projected(calibrated), 1, eq2.gn_out.weight, eq2.gn_out.bias))
    out = eq2(skip, prior)
    torch.testing.assert_close(out - skip, ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(cat(skip, prior),
        F.gelu(F.group_norm(projected(prior), 1, eq2.gn_out.weight, eq2.gn_out.bias)),
        atol=1e-5, rtol=1e-4)
    assert len([m for m in eq2.modules() if isinstance(m, nn.Conv3d)]) == 1
    assert eq2.mix.weight.shape == (128, 128 + channels, 1, 1, 1)
    out.square().mean().backward()
    for arg in (skip, prior, *eq2.parameters()):
        assert arg.grad is not None and arg.grad.isfinite().all() and arg.grad.norm() > 0
    assert all(type(value) is float for value in eq2.telemetry.values())
    with torch.no_grad():
        eq2.gn_out.weight.zero_()
        eq2.gn_out.bias.zero_()
    torch.testing.assert_close(eq2(skip, prior), skip)
    with pytest.raises(ValueError, match="grid"):
        eq2(skip, prior.transpose(-1, -2))
