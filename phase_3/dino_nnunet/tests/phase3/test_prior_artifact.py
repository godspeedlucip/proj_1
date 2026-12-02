import json
import os
from pathlib import Path

import pytest
import torch

from nnunetv2.phase3.prior_weights import file_sha256, load_ssl_weights, prepare_prior_artifact
from nnunetv2.phase3.swin_prior import SwinPriorEncoder


def test_audited_ssl_load_and_reject_shape_conflict(tmp_path):
    encoder = SwinPriorEncoder(execute_through="layers2")
    weights = tmp_path / "weights.pt"
    state = encoder.swinViT.state_dict()
    torch.save({"state_dict": {f"module.swin_vit.{k}": v for k, v in state.items()}}, weights)
    report = load_ssl_weights(encoder, weights, expected_sha256=file_sha256(weights))
    assert report.loaded_parameter_fraction == 1.0
    artifact = prepare_prior_artifact(weights, tmp_path / "artifact.json")
    assert json.loads(artifact.read_text(encoding="utf-8"))["sha256"] == report.sha256
    bad = dict(state)
    bad["patch_embed.proj.weight"] = bad["patch_embed.proj.weight"][:1]
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="shape mismatch"):
        load_ssl_weights(encoder, tmp_path / "bad.pt")


@pytest.mark.prior_artifact
def test_official_ssl_weights_match_complete_monai_backbone():
    default = Path(__file__).resolve().parents[4] / "tmp/fdk_v3/official_ssl/model_swinvit.pt"
    weights = Path(os.getenv("PHASE3_SSL_WEIGHTS", str(default)))
    if not weights.is_file():
        pytest.skip("Official SSL weights not present")
    report = load_ssl_weights(SwinPriorEncoder(execute_through="layers3"), weights)
    assert report.loaded_parameter_fraction == 1.0
    assert not report.missing and not report.unexpected
    assert len(report.loaded) > 100


def test_dino_artifact_rejects_wrong_kind_hash_and_missing_block(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from torch import nn
    from nnunetv2.phase3 import dino_prior
    from nnunetv2.phase3.prior_weights import initialize_prior

    def vit():
        return nn.ModuleDict({"blocks": nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])})

    monkeypatch.setattr(dino_prior, "_construct_vit", vit)
    target = vit()
    network = SimpleNamespace(prior=SimpleNamespace(vit_model=target),
                              config=SimpleNamespace(prior_kind="3dino", prior_init="ssl"))
    state = {name: torch.ones_like(t) for name, t in target.state_dict().items()}
    weights = tmp_path / "weights.pth"
    torch.save({"teacher": {f"module.backbone.{k}": v for k, v in state.items()}}, weights)
    artifact = prepare_prior_artifact(weights, tmp_path / "dino.json", kind="3dino")
    original = json.loads(artifact.read_text(encoding="utf8"))
    before = {k: v.clone() for k, v in target.state_dict().items()}

    def unchanged():
        for k, v in target.state_dict().items():
            torch.testing.assert_close(v, before[k])

    swin = prepare_prior_artifact(weights, tmp_path / "swin.json")
    with pytest.raises(ValueError, match="kind"):
        initialize_prior(network, swin)
    artifact.write_text(json.dumps(dict(original, sha256="0"*64)), encoding="utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        initialize_prior(network, artifact)
    unchanged()
    for update, pattern in (({"blocks.1.bias": None}, "missing"),
                            ({"backbone.blocks.1.bias": state["blocks.1.bias"]}, "collision"),
                            ({"blocks.1.bias": torch.ones(3)}, "shape")):
        payload = dict(state, **update)
        if payload["blocks.1.bias"] is None:
            del payload["blocks.1.bias"]
        torch.save(payload, weights)
        with pytest.raises(ValueError, match=pattern):
            prepare_prior_artifact(weights, tmp_path / "bad.json", kind="3dino")
        unchanged()
    torch.save(state, weights)
    good = prepare_prior_artifact(weights, tmp_path / "good.json", kind="3dino")
    report = initialize_prior(network, good)
    assert report.loaded_parameter_fraction == 1.0 and report.kind == "3dino"
    for k, v in target.state_dict().items():
        torch.testing.assert_close(v, state[k])
    network.config.prior_init = "random"
    with pytest.raises(ValueError, match="new SSL"):
        initialize_prior(network, good)


@pytest.mark.prior_artifact
def test_official_dino_artifact(tmp_path):
    from types import SimpleNamespace
    from nnunetv2.phase3.dino_prior import _construct_vit
    from nnunetv2.phase3.prior_weights import initialize_prior
    path = os.getenv("PHASE3_3DINO_WEIGHTS")
    if not path:
        pytest.skip("Set PHASE3_3DINO_WEIGHTS to the authorized official weight file")
    artifact = prepare_prior_artifact(Path(path), tmp_path / "dino.json", kind="3dino")
    network = SimpleNamespace(prior=SimpleNamespace(vit_model=_construct_vit()),
                              config=SimpleNamespace(prior_kind="3dino", prior_init="ssl"))
    report = initialize_prior(network, artifact)
    assert report.loaded_parameter_fraction == 1.0
    assert not report.missing and not report.unexpected and len(report.loaded) > 300
