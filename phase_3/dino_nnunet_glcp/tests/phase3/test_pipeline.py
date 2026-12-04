"""Public-command smoke flow on isolated synthetic source groups."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from nnunetv2.phase3.data_conversion import PreparedFold
from nnunetv2.phase3.launch import model_folder
from nnunetv2.phase3.nifti_io import read_nifti
from nnunetv2.phase3.manifest import load_manifest, load_splits
from nnunetv2.phase3.provenance import file_sha256, validate_prediction_provenance
import pytest
from .fixtures import synthetic_dataset


ROOT = Path(__file__).resolve().parents[2]


def _cli(*args, env=None, timeout=180):
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT), PYTHONUTF8="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    environment.update(env or {})
    result = subprocess.run([sys.executable, "-m", "nnunetv2.phase3.cli", *map(str, args)],
                            cwd=ROOT, env=environment, encoding="utf-8", capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    return result.stdout


def test_public_cli_prepare_train_resume_predict_evaluate(tmp_path):
    source = tmp_path / "中文 空格" / "source"
    manifest, splits = synthetic_dataset(source, shape=(17, 19, 21))
    # One held-out source exceeds the 32^3 smoke patch and remains outside training statistics.
    large_shape = (33, 37, 35)
    image = np.zeros(large_shape, np.float32)
    label = np.zeros(large_shape, np.uint8)
    label[3:25, 15:17, 18:20] = 1
    image += label
    for name, array in (("case_3_0000", image), ("case_3", label)):
        nii = nib.Nifti1Image(array, np.diag([.2, .2, .2, 1.]))
        nii.header.set_xyzt_units("mm")
        nib.save(nii, source / f"{name}.nii.gz")
    output = tmp_path / "中文 空格" / "prepared"
    _cli("validate-data", "--manifest", manifest, "--splits", splits, "--run-kind", "smoke")
    _cli("prepare", "--manifest", manifest, "--splits", splits, "--source-fold", 0,
         "--dataset-id", 914, "--config", "smoke", "--output", output)
    record = PreparedFold.from_dict(json.loads((output / "prepared.json").read_text(encoding="utf-8")))
    assert record.nnunet_fold == 0 and set(record.source_cases) == set(record.train_ids + record.validation_ids)
    fingerprint = json.loads((record.preprocessed_dir / "dataset_fingerprint.json").read_text(encoding="utf-8"))
    assert "case_3" not in fingerprint["case_ids"]
    prepared_path = output / "prepared.json"
    _cli("train", "--prepared", prepared_path, "--config", "smoke", "--device", "cpu")
    fold = model_folder(record)
    best = fold / "checkpoint_best.pth"
    assert best.is_file() and (fold / "checkpoint_latest.pth").is_file()
    before = torch.load(best, map_location="cpu", weights_only=False)
    assert before["phase3_state"]["data_digest"] == record.data_digest
    _cli("train", "--prepared", prepared_path, "--config", "smoke", "--device", "cpu", "--resume")
    after = torch.load(fold / "checkpoint_final.pth", map_location="cpu", weights_only=False)
    assert after["current_epoch"] == 2 and after["phase3_state"]["global_step"] == 4
    model_dir = fold.parent
    predictions = tmp_path / "中文 空格" / "predictions"
    _cli("predict", "--model-dir", model_dir, "--mode", "experimental",
         "--manifest", manifest, "--splits", splits, "--source-fold", 0,
         "--split-name", "test", "--device", "cpu", "--output", predictions)
    probability, prob_meta = read_nifti(predictions / "case_3_prob.nii.gz")
    mask, mask_meta = read_nifti(predictions / "case_3_mask.nii.gz")
    assert probability.shape == (35, 37, 33) and mask.shape == probability.shape
    assert np.array_equal(prob_meta.affine, mask_meta.affine)
    assert (predictions / "prediction_run.json").is_file()
    metrics = tmp_path / "中文 空格" / "metrics"
    _cli("evaluate", "--predictions", predictions, "--manifest", manifest,
         "--splits", splits, "--source-fold", 0, "--split-name", "test",
         "--output", metrics)
    summary = json.loads((metrics / "summary.json").read_text(encoding="utf-8"))
    assert summary["case_count"] == 1 and summary["group_count"] == 1
    import csv
    from nnunetv2.phase3.acquisition_run import check_result_identity
    prediction_record = json.loads((predictions / "prediction_run.json").read_text(encoding="utf8"))
    with (metrics / "metrics_per_case.csv").open(newline="", encoding="utf8") as stream:
        assert check_result_identity(prediction_record, summary, list(csv.DictReader(stream)),
                                     expected_checkpoint=file_sha256(best),
                                     expected_cases={"case_3": "g3"}, split_name="test")
    external = tmp_path / "中文 空格" / "external"
    external_image = source / "case_0_0000.nii.gz"
    _cli("predict", "--model-dir", model_dir, "--mode", "external",
         "--image", external_image, "--case-id", "external_0", "--device", "cpu",
         "--output", external)
    external_record = json.loads((external / "prediction_run.json").read_text(encoding="utf-8"))
    assert external_record["mode"] == "external"
    assert external_record["input_sha256"] == file_sha256(external_image)
    assert external_record["checkpoint_sha256"] == file_sha256(best)
    assert external_record["outputs"]["probability_sha256"] == file_sha256(external / "external_0_prob.nii.gz")
    with pytest.raises(ValueError):
        validate_prediction_provenance(external_record, load_manifest(manifest, require_labels=True),
                                       load_splits(splits)[0], source_fold=0, split_name="test")


def run_dino_cli_smoke(tmp_path, *, device, weights=None, patch=(32, 32, 32), batch_size=1,
                       preset="dino_full_gdl", tubular=None, external_volume=None):
    from nnunetv2.phase3.cli import load_preset

    # This fixture halts *after* the native latest write; no test switches
    # are needed in the production CLI or trainer.
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    stub = "\n".join([
        "import os",
        "from pathlib import Path",
        "from nnunetv2.training.nnUNetTrainer.phase3.nnUNetTrainerPhase3 import nnUNetTrainerPhase3",
        "save = nnUNetTrainerPhase3.save_checkpoint",
        "def interrupt(self, filename):",
        "    save(self, filename)",
        "    if os.getenv('TEST_STOP_AFTER_EPOCH_1') and self.current_epoch == 1 and Path(filename).name == 'checkpoint_latest.pth':",
        "        raise SystemExit(0)",
        "nnUNetTrainerPhase3.save_checkpoint = interrupt",
        "if os.getenv('TEST_DINO_SUBSTITUTE'):",
        "    from pytest import MonkeyPatch",
        "    from tests.phase3.test_dino_prior import fake_upstream",
        "    fake_upstream(MonkeyPatch())",
        "",
    ])
    (hooks / "sitecustomize.py").write_text(stub, encoding="utf8")
    env = {"PYTHONPATH": os.pathsep.join((str(hooks), str(ROOT)))}
    temporary_weights = weights is None
    if temporary_weights:
        env["TEST_DINO_SUBSTITUTE"] = "1"
        weights = tmp_path / "substitute.pth"
        torch.save(torch.nn.Conv3d(1, 1, 1).state_dict(), weights)
    else:
        from shutil import copy2
        staged = tmp_path / "official_weights.pth"
        try:
            os.link(weights, staged)
        except OSError:
            copy2(weights, staged)
        weights = staged
    artifact = tmp_path / "prior.json"
    timeout = 1200 if device == "cuda" else 180
    call = lambda *args, stop=False: _cli(*args, env=dict(env, **({"TEST_STOP_AFTER_EPOCH_1": "1"} if stop else {})), timeout=timeout)
    call("prepare-prior", "--kind", "3dino", "--weights", weights, "--output", artifact)
    overrides = {
        "run_kind": "smoke", "cnn": {"patch_size": list(patch), "batch_size": batch_size},
        "training": {"max_optimizer_steps": 4, "updates_per_epoch": 2},
    }
    if tubular is not None:
        overrides["tubular"] = {"enabled": tubular}
    resolved = load_preset(preset, overrides=overrides)
    cfg = resolved.to_dict()
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg), encoding="utf8")
    manifest, splits = synthetic_dataset(tmp_path / "source", shape=(17, 19, 21))
    folder = tmp_path / "prepared"
    call("prepare", "--config", config, "--manifest", manifest, "--splits", splits,
         "--source-fold", 0, "--dataset-id", 941, "--output", folder)
    prepared = folder / "prepared.json"
    record = PreparedFold.from_dict(json.loads(prepared.read_text(encoding="utf8")))
    train = ("train", "--config", config, "--prepared", prepared, "--device", device)
    call(*train, "--prior-artifact", artifact, stop=True)
    fold = model_folder(record)
    first = torch.load(fold / "checkpoint_latest.pth", map_location="cpu", weights_only=False)
    assert first["phase3_state"]["global_step"] == 2 and not (fold / "checkpoint_final.pth").exists()
    assert first["phase3_state"]["prior_fusion_identity"]["prior_kind"] == "3dino"
    assert first["optimizer_state"]["state"]
    weights_sha256 = first["phase3_state"]["prior_load_report"]["sha256"]
    parameter_count = sum(t.numel() for t in first["network_weights"].values())
    frozen = {k: t.clone() for k, t in first["network_weights"].items() if "vit_model" in k} if device == "cpu" else {}
    del first
    artifact.rename(artifact.with_suffix(".offline"))
    weights.rename(weights.with_suffix(".offline"))
    call(*train, "--resume")
    final = torch.load(fold / "checkpoint_final.pth", map_location="cpu", weights_only=False)
    state = final["phase3_state"]
    from nnunetv2.phase3.checkpointing import validate_v2_checkpoint_identity
    from nnunetv2.phase3.config import resolve_config
    phase3 = json.loads((fold.parent / "plans.json").read_text(encoding="utf8"))["phase3"]
    cfg_resolved = resolve_config(cfg)
    validate_v2_checkpoint_identity(cfg_resolved, phase3, final)
    for field, value in (("prior_fusion_identity", dict(state["prior_fusion_identity"], prior_kind="swin")),
                         ("config_digest", "wrong")):
        with pytest.raises(ValueError, match="mismatch"):
            validate_v2_checkpoint_identity(cfg_resolved, phase3,
                                            {"phase3_state": dict(state, **{field: value})})
    assert final["current_epoch"] == 2 and state["global_step"] == 4
    assert state["train_loader_state"] and state["val_loader_state"]
    assert final["optimizer_state"]["state"]
    for name, initial in frozen.items():
        torch.testing.assert_close(initial, final["network_weights"][name], rtol=0, atol=0)
    del final

    wrong = tmp_path / "wrong.json"
    cfg["prior"]["init"] = "random"
    wrong.write_text(json.dumps(cfg), encoding="utf8")
    with pytest.raises(AssertionError, match="do not match"):
        call("train", "--config", wrong, "--prepared", prepared, "--device", device, "--resume")
    source = external_volume
    if source is None:
        source = tmp_path / "unlabeled_fdk.nii.gz"
        external_data = np.random.default_rng(415).random((patch[0]+1, 17, 21), dtype=np.float32)
        affine = np.diag([.2, .2, .2, 1.])
        affine[:3, 3] = (3.5, -2., 7.)
        nii = nib.Nifti1Image(external_data, affine)
        nii.header.set_xyzt_units("mm")
        nib.save(nii, source)
    source_data, source_meta = read_nifti(source)
    if external_volume is not None:
        assert any(size > edge for size, edge in zip(source_data.shape, patch)), "Use a multi-tile FDK case"
    first_probability = None
    sliding_seconds = []
    for key in ("first", "reloaded"):
        output = tmp_path / key
        started = perf_counter()
        call("predict", "--model-dir", fold.parent, "--mode", "external", "--image", source,
             "--checkpoint", "checkpoint_final.pth", "--device", device,
             "--precision", "fp32", "--output", output)
        sliding_seconds.append(perf_counter() - started)
        report = json.loads((output / "prediction_run.json").read_text(encoding="utf8"))
        assert report["precision"] == "fp32"
        p, p_meta = read_nifti(output / "external_0_prob.nii.gz")
        m, m_meta = read_nifti(output / "external_0_mask.nii.gz")
        assert p.shape == m.shape == source_data.shape
        np.testing.assert_allclose(p_meta.affine, source_meta.affine)
        np.testing.assert_allclose(m_meta.affine, source_meta.affine)
        np.testing.assert_allclose(p_meta.header.get_zooms(), source_meta.header.get_zooms())
        np.testing.assert_allclose(m_meta.header.get_zooms(), source_meta.header.get_zooms())
        assert np.array_equal(m, p > .5)
        if first_probability is not None:
            np.testing.assert_allclose(p, first_probability, atol=1e-5, rtol=1e-4)
        first_probability = p
    if resolved.glcp_enabled and device == "cpu":
        predicted, metrics = tmp_path / "test_predictions", tmp_path / "test_metrics"
        split_args = ("--manifest", manifest, "--splits", splits, "--source-fold", 0, "--split-name", "test")
        call("predict", "--model-dir", fold.parent, "--mode", "experimental", "--device", device,
             "--output", predicted, *split_args)
        call("evaluate", "--predictions", predicted, "--skeleton-tolerance-mm", "0.4", "--output", metrics,
             *split_args)
        summary = json.loads((metrics / "summary.json").read_text(encoding="utf8"))
        assert summary["case_count"] > 0 and summary["skeleton_tolerance_mm"] == 0.4
    # Resume may truncate the first log to a saved offset, so inspect all
    # epoch logs in this isolated output and deduplicate by successful step.
    steps = {}
    for log in sorted(fold.glob("training_log_*.txt")):
        for line in log.read_text(encoding="utf8").splitlines():
            if "phase3_step " in line:
                item = json.loads(line.split("phase3_step ", 1)[1])
                steps[item["global_step"]] = item
    assert set(steps) == {1, 2, 3, 4}
    if resolved.glcp_enabled:
        assert all(step["glcp"]["target_seconds"] > 0 for step in steps.values())
    return {"steps": [steps[k] for k in sorted(steps)], "state_tensors_numel": parameter_count,
            "weights_sha256": weights_sha256, "sliding_cli_seconds": sliding_seconds,
            "sliding_original_shape": list(source_data.shape)}


def test_dino_public_cli_resume_offline_and_predict(tmp_path):
    run_dino_cli_smoke(tmp_path, device="cpu")
