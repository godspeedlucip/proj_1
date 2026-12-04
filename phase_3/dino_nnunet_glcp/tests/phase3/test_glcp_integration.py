import copy
import csv
from dataclasses import fields
import json
from pathlib import Path

import pytest
import torch

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.phase3 import glcp_losses
from nnunetv2.phase3.cli import load_preset
from nnunetv2.phase3.config import config_digest
from nnunetv2.phase3.dino_experiment import PAIR_KEYS
from nnunetv2.phase3.glcp_experiment import compare, make_arm_configs
from nnunetv2.phase3.provenance import file_sha256
from nnunetv2.training.nnUNetTrainer.phase3.nnUNetTrainerPhase3 import nnUNetTrainerPhase3
from .test_dino_prior import fake_upstream
from .test_pipeline import run_dino_cli_smoke
from .test_trainer import _trainer


def _smoke_config(preset="dino_glcp_full_gdl"):
    return load_preset(preset, overrides={
        "run_kind": "smoke", "cnn": {"patch_size": [32]*3, "batch_size": 1},
        "prior": {"init": "random"},
        "training": {"max_optimizer_steps": 4, "updates_per_epoch": 2},
    })


def _has_gradient(layer):
    grad = layer.weight.grad
    return grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_glcp_two_steps_update_heads_and_freeze_vit(tmp_path, monkeypatch):
    fake_upstream(monkeypatch)
    trainer = _trainer(tmp_path, monkeypatch, config=_smoke_config())
    trainer.initialize()
    train, validation = trainer.get_dataloaders()
    network = trainer.network
    vit = network.prior.vit_model
    frozen = {name: p.detach().clone() for name, p in vit.named_parameters()}
    heads = (network.glcp.skeleton_head, network.glcp.discontinuity_head, network.glcp.residual_head)
    before = [head.weight.detach().clone() for head in heads]
    first = trainer.train_step(next(train))
    assert first["global_step"] == 1 and first["target_seconds"] > 0
    assert "discontinuity_sample_count" in first
    assert all(_has_gradient(head) and not torch.equal(head.weight, old)
               for head, old in zip(heads, before))
    assert trainer.train_step(next(train))["global_step"] == 2
    assert _has_gradient(network.glcp.context_projection)
    assert _has_gradient(network.glcp.spatial_context)
    assert _has_gradient(network.prior.adapter.spm)
    first_cnn_conv = next(layer for layer in network.encoder.modules() if isinstance(layer, torch.nn.Conv3d))
    assert _has_gradient(first_cnn_conv)
    assert all(not p.requires_grad and p.grad is None and torch.equal(p, frozen[name])
               for name, p in vit.named_parameters())
    assert trainer.validation_step(next(validation))["local_ce"] >= 0


def _reload(trainer, *, plans=None):
    plans = copy.deepcopy(trainer.plans_manager.plans if plans is None else plans)
    plans["continue_training"] = True
    return nnUNetTrainerPhase3(plans, "3d_fullres", 0, trainer.dataset_json, device=torch.device("cpu"))


def test_glcp_retry_and_checkpoint_predictor_round_trip(tmp_path, monkeypatch):
    fake_upstream(monkeypatch)
    trainer = _trainer(tmp_path / "glcp", monkeypatch, config=_smoke_config())
    trainer.on_train_start()
    trainer.grad_scaler = torch.GradScaler("cpu", init_scale=8.)
    targets_seen, updates = [], []
    build = glcp_losses.build_glcp_targets

    def capture(initial, target, *args, **kwargs):
        mined = build(initial, target, *args, **kwargs)
        targets_seen.append((initial.detach().clone(), mined))
        return mined

    monkeypatch.setattr(glcp_losses, "build_glcp_targets", capture)
    handle = trainer.optimizer.register_step_post_hook(lambda *_: updates.append(True))

    def overflow_once(grad):
        if len(targets_seen) == 1:
            return torch.full_like(grad, float("inf"))
        return grad

    overflow = trainer.network.glcp.residual_head.bias.register_hook(overflow_once)
    batch = next(trainer.dataloader_train)
    result = trainer.train_step(batch)
    overflow.remove()
    handle.remove()
    assert result["amp_overflow_retries"] == 1 and trainer.global_step == 1 and updates == [True]
    (initial1, first), (initial2, second) = targets_seen
    assert torch.equal(initial1, initial2)
    assert all(torch.equal(getattr(first, f.name), getattr(second, f.name)) for f in fields(first))

    trainer.train_step(next(trainer.dataloader_train))
    trainer.current_epoch = 1
    checkpoint = Path(trainer.output_folder) / "checkpoint_latest.pth"
    trainer.save_checkpoint(str(checkpoint))
    resumed = _reload(trainer)
    resumed.load_checkpoint(checkpoint)
    resumed.on_train_start()
    assert resumed.global_step == 2 and resumed.config.glcp.version == "glcp_v1"
    predictor = nnUNetPredictor(device=torch.device("cpu"), use_mirroring=False)
    predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent), (0,), checkpoint.name)
    assert predictor.phase3_checkpoint_config_digest == config_digest(trainer.config)
    trainer.network.set_deep_supervision(False)
    with torch.no_grad():
        expected = trainer.network.eval()(batch["data"])
        observed = predictor.network.eval()(batch["data"])
    assert isinstance(observed, torch.Tensor)
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    assert resumed.train_step(next(resumed.dataloader_train))["global_step"] == 3
    trainer._phase3_tensorboard.close()
    resumed._phase3_tensorboard.close()

    legacy_config = _smoke_config("dino_full_gdl")
    legacy = _trainer(tmp_path / "legacy", monkeypatch, config=legacy_config)
    legacy.on_train_start()
    legacy_checkpoint = Path(legacy.output_folder) / checkpoint.name
    legacy.save_checkpoint(str(legacy_checkpoint))
    legacy_resumed = _reload(legacy)
    legacy_resumed.load_checkpoint(legacy_checkpoint)
    assert legacy_resumed.network.glcp is None
    predictor.initialize_from_trained_model_folder(str(legacy_checkpoint.parent.parent), (0,), checkpoint.name)
    assert predictor.network.glcp is None and predictor.phase3_checkpoint_config_digest == config_digest(legacy_config)
    with pytest.raises(ValueError, match="config_digest"):
        _reload(legacy).load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="config_digest"):
        resumed.load_checkpoint(legacy_checkpoint)
    legacy._phase3_tensorboard.close()


def test_glcp_public_cli_resume_predict_and_evaluate(tmp_path):
    run_dino_cli_smoke(tmp_path, device="cpu", preset="dino_glcp_full_gdl")


def test_glcp_formal_report_checks_recipe_weights_and_group_equal_deltas(tmp_path):
    configs = make_arm_configs(patch=(96, 96, 96), batch_size=1, seed=2026, spacing=(.2, .2, .2))
    assert not configs["A"].tubular.enabled and configs["B"].tubular.enabled and configs["C"].glcp_enabled
    model_dirs = []
    digest = "a"*64
    case_groups = {"case_1": "g1", "case_2": "g1", "case_3": "g2"}
    cohort = dict(source_fold=0, split_name="test", manifest_digest=digest, split_digest=digest,
                  projection_sources=dict.fromkeys(case_groups, "ideal_mask"), stats_digest=digest,
                  target_semantics="stent_struts", case_groups=case_groups,
                  image_sha256=dict.fromkeys(case_groups, digest), label_sha256=dict.fromkeys(case_groups, digest),
                  precision="native")
    assert set(cohort) == set(PAIR_KEYS)
    for arm, config in configs.items():
        directory = tmp_path / arm
        model_dirs.append(directory)
        checkpoint = directory / "fold_0" / "checkpoint_best.pth"
        checkpoint.parent.mkdir(parents=True)
        torch.save({"phase3_state": {"arm": arm, "prior_load_report": {"kind": "3dino", "sha256": digest,
                                                                     "source": {"revision": "test"}}}}, checkpoint)
        provenance = dict(cohort, config=config.to_dict(), config_digest=config_digest(config),
                          checkpoint_config_digest=config_digest(config), checkpoint_sha256=file_sha256(checkpoint),
                          checkpoint_name=checkpoint.name)
        (directory / "summary.json").write_text(json.dumps({"skeleton_tolerance_mm": .4, "provenance": provenance}))
        rows = [dict(case_id=case, group_id=group, dice=.9 if arm == "C" else .905,
                     skeleton_precision=.8, skeleton_recall=.5 + delta if arm == "C" else .5)
                for (case, group), delta in zip(case_groups.items(), (.05, .15, .3))]
        with (directory / "metrics_per_case.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    report = compare(tmp_path, model_dirs)
    assert report["metric_criteria_met"] and report["weights"]["sha256"] == digest
    pair = report["pairs"]["C-B"]
    assert pair["groups"]["g1"]["delta_skeleton_recall"] == pytest.approx(.1)
    assert pair["group_equal_mean"]["delta_skeleton_recall"] == pytest.approx(.2)
    checkpoint = model_dirs[-1] / "fold_0" / "checkpoint_best.pth"
    checkpoint.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="evaluated file"):
        compare(tmp_path, model_dirs)
