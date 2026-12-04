import torch

from nnunetv2.phase3.cli import load_preset
from nnunetv2.phase3.glcp import GLCPRefinement, GLCPTrainingOutput
from .test_dino_network import _model
from .test_dino_prior import fake_upstream
from .test_network_baseline import plans_pair


def test_glcp_zero_initialized_delta():
    module = GLCPRefinement(5, 8)
    features = torch.randn(2, 5, 4, 5, 6)
    initial = torch.randn(2, 2, 4, 5, 6)
    final, skeleton, discontinuity = module(features, initial)
    assert torch.equal(final, initial)
    assert final.shape == skeleton.shape == discontinuity.shape == initial.shape


def test_neighbor_context_changes_center_prediction():
    module = GLCPRefinement(1, 8)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()
        module.context_projection.weight[0, 0, 0, 0, 0] = 1
        module.spatial_context.weight[0, 0, 1, 1, 2] = 1
        module.residual_head.weight[1, 0, 0, 0, 0] = 1
    features = torch.zeros(2, 1, 3, 3, 3)
    features[1, 0, 1, 1, 2] = 1
    initial = torch.zeros(2, 2, 3, 3, 3)
    initial[:, 0] = 1
    final, _, _ = module(features, initial)
    assert final[:, :, 1, 1, 1].argmax(1).tolist() == [0, 1]


def test_glcp_network_preserves_deep_supervision_and_predictor_contract(plans_pair, monkeypatch):
    torch.set_num_threads(2)
    fake_upstream(monkeypatch)
    plans = plans_pair[0].plans
    cfg = load_preset("dino_glcp_full_gdl", overrides={"cnn": {"patch_size": [32]*3, "batch_size": 1}})
    glcp = _model(plans, cfg.to_dict()).eval()
    raw = cfg.to_dict()
    del raw["glcp"]
    base = _model(plans, raw).eval()
    with torch.no_grad():
        glcp.glcp.residual_head.bias[1] = 1
        data = torch.randn(1, 2, 32, 32, 32)
        outputs = glcp(data)
        auxiliary = glcp(data, return_glcp_aux=True)
        normal = base(data)
        assert isinstance(auxiliary, GLCPTrainingOutput)
        assert [x.shape[2:] for x in outputs] == [(n, n, n) for n in (32, 16, 8, 4)]
        assert torch.equal(auxiliary.initial_logits, normal[0])
        assert not torch.equal(outputs[0], normal[0])
        for actual, expected in zip(outputs[1:], normal[1:]):
            assert torch.equal(actual, expected)
        assert torch.equal(outputs[0], auxiliary.segmentation[0])
        glcp.set_deep_supervision(False)
        prediction = glcp(data)
        assert isinstance(prediction, torch.Tensor)
        assert prediction.shape == (1, 2, 32, 32, 32)
        assert torch.equal(prediction, outputs[0])
