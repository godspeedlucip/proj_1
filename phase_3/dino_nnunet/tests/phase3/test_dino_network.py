import copy

import torch

from nnunetv2.phase3.cli import load_preset
from nnunetv2.phase3.config import PRIOR_SPECS, config_digest, resolve_config
from nnunetv2.phase3.network import build_phase3_network
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from .test_dino_prior import fake_upstream
from .test_network_baseline import plans_pair


def _model(base, raw):
    config = resolve_config(raw)
    plans = copy.deepcopy(base)
    plans["phase3"].update(config=raw, config_digest=config_digest(config),
                           schema_version=config.schema_version)
    if config.prior_kind != "none":
        plans["phase3"]["quarter_skip"] = {"stage": 2, "channels": 128}
    manager = PlansManager(plans)
    return build_phase3_network(manager, manager.get_configuration("3d_fullres"), 2, 2)


def test_dino_changes_only_quarter_decoder_skip(plans_pair, monkeypatch):
    torch.set_num_threads(2)
    fake_upstream(monkeypatch)
    base = plans_pair[0].plans
    d_raw = load_preset("dino", overrides={"cnn": {"patch_size": [32]*3, "batch_size": 1}}).to_dict()
    a_raw = copy.deepcopy(d_raw)
    a_raw["prior"] = dict(PRIOR_SPECS["none"], kind="none", init="none")
    a_raw["fusion"] = {"mode": "none", "target_stride": None}
    c_raw, cat_raw = copy.deepcopy(d_raw), copy.deepcopy(d_raw)
    c_raw["prior"]["init"] = "random"
    cat_raw["fusion"]["mode"] = "concat"
    a, c, d, cat = (_model(base, raw) for raw in (a_raw, c_raw, d_raw, cat_raw))
    for p, q in zip(c.prior.parameters(), d.prior.parameters()):
        assert torch.equal(p, q)
    for p, q in zip(c.encoder.parameters(), d.encoder.parameters()):
        assert torch.equal(p, q)
    f, fcat = d.skip_fusions["2"], cat.skip_fusions["2"]
    assert len(d.skip_fusions) == 1 and d.bottleneck is None
    torch.testing.assert_close(f.mix.weight, fcat.mix.weight)
    torch.testing.assert_close(f.gn_out.weight, fcat.gn_out.weight)

    def capture(model, input):
        records, handles = [], []
        for idx, layer in enumerate(model.decoder.stages):
            channels = (256, 128, 64, 32)[idx]
            handles.append(layer.register_forward_pre_hook(
                lambda _, args, n=channels: records.append(args[0][:, -n:])))
        try:
            return model(input), records
        finally:
            for h in handles:
                h.remove()

    x = torch.randn(1, 2, 32, 32, 32)
    for left, right in zip(a.encode_cnn(x), d.encode_cnn(x)):
        torch.testing.assert_close(left, right)
    a.eval(), d.eval()
    with torch.no_grad():
        normal, plain_skips = capture(a, x)
        fused, dino_skips = capture(d, x)
        assert [not torch.equal(left, right) for left, right in zip(plain_skips, dino_skips)] == [
            False, True, False, False]
        assert not torch.equal(normal[0], fused[0])
        muted = _model(base, d_raw).eval()
        muted.skip_fusions["2"].gn_out.weight.zero_()
        muted.skip_fusions["2"].gn_out.bias.zero_()
        for observed, expected in zip(muted(x), normal):
            torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-4)
    d.train()
    outputs = d(x)
    assert [y.shape[2:] for y in outputs] == [(n, n, n) for n in (32, 16, 8, 4)]
    outputs[0].square().mean().backward()
    assert d.prior.adapter.spm.weight.grad.norm() > 0
    assert all(p.grad is None for p in d.prior.vit_model.parameters())
    d.set_deep_supervision(False)
    assert d(x).shape == (1, 2, 32, 32, 32)


def test_swin_control_executes_only_stride4_features(plans_pair):
    from nnunetv2.phase3.swin_prior import SwinPriorEncoder
    torch.set_num_threads(2)
    base = plans_pair[0].plans
    raw = load_preset("dino", overrides={"cnn": {"patch_size": [32]*3, "batch_size": 1}}).to_dict()
    raw["prior"] = dict(PRIOR_SPECS["swin"], kind="swin", init="ssl")
    arm = _model(base, raw).eval()
    later_calls = []
    handle = arm.prior.swinViT.layers2[0].register_forward_hook(lambda *_: later_calls.append(1))
    with torch.no_grad():
        features = arm._prior_features(torch.rand(1, 2, 32, 32, 32))
    handle.remove()
    assert list(features) == [4] and features[4].shape == (1, 96, 8, 8, 8)
    assert not later_calls
    assert arm.prior.swinViT.state_dict().keys() == SwinPriorEncoder(execute_through="layers3").swinViT.state_dict().keys()
