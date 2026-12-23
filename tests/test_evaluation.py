from argparse import Namespace

import numpy as np
import pytest
import tifffile
import torch


def test_single_image_without_labels(tmp_path, monkeypatch):
    from marker_depth import evaluate
    from marker_depth.train import Trainer
    from marker_depth.network import SCALE
    device = torch.device("cpu")
    trainer = Trainer("E", 4101, device, 2)
    path = tmp_path / "smoke.pt"
    trainer.save(path, dict(arm="E", seed=4101, scale=SCALE, smoke=True))
    image = tmp_path / "test.tif"
    tifffile.imwrite(image, np.ones((49, 51), dtype=np.float32))
    args = Namespace(checkpoint=path, image=image, xy=[3,5,45,40], out=tmp_path/"pred", device=device)
    monkeypatch.setattr(evaluate, "MANIFEST", tmp_path/"absent")
    evaluate.predict(args)
    assert list(args.out.iterdir()) == [args.out / "depth_mm.tif"]
    mm = tifffile.imread(args.out / "depth_mm.tif")
    assert mm.shape == (49,51) and mm.dtype == np.float32 and np.isfinite(mm).all() and mm.min() >= 0
    with pytest.raises(FileExistsError):
        evaluate.predict(args)


def test_stats_and_markers():
    from marker_depth.evaluate import statistics
    y = torch.tensor([[[[0.,1.,2.,0.]]]])
    marker = y == 2
    def metrics(q):
        return statistics(q,y,marker)[0]
    assert metrics(y)["fg_sse"] == 0 and metrics(y)["body_dice"] == 1
    q = torch.tensor([[[[.25, .5, 0., 0.]]]])
    row = metrics(q)
    assert row["body_dice"] == pytest.approx(2/3)
    assert row["fg_sse"] == 4.25 and row["body_sae"] == .5
    assert row["bg_sae"] == .25 and row["full_sse"] == 4.3125


def test_patient_and_paired_statistics():
    from marker_depth.report import patients, compare, means
    views = [dict(case=c, series="ring_stent", view=i, fg_sse=0 if i else 31*v,
                  fg_n=1 if i else 2, body_sae=0, body_sse=0, body_n=1, full_sse=0, n=3,
                  bg_sae=0, body_dice=1.) for c,v in (("a",1),("b",9)) for i in range(30)]
    result = patients(views)
    assert means(result)["fg_rmse"] == pytest.approx(5**.5)
    assert set(result) == {"a","b"} and result["b"]["fg_mse"] == 9
    same = compare(result,result)
    assert same["fg_rmse"]["ci95"] == [0,0] and same["ties"] == 2
    with pytest.raises(ValueError):
        patients(views[:-1])
    with pytest.raises(ValueError):
        patients(views[:-1]+views[:1])


def test_points_diagnostics():
    from marker_depth.evaluate import prompts
    rows = [dict(case=c, view=i,points=[[x,i],[x+2,i]]) for c,x in (("a",1),("b",5)) for i in range(3)]
    a = prompts(rows,"gt")
    torch.testing.assert_close(prompts(rows,"swap"),a.flip(1))
    torch.testing.assert_close(prompts(rows,"mismatch"),a.roll(-3,0))
    assert torch.isnan(prompts(rows,"missing")[:,1]).all()
    torch.testing.assert_close(prompts(rows,"jitter2"),prompts(rows,"jitter2"))


def test_paired_report_roundtrip_and_integrity(tmp_path, monkeypatch):
    from marker_depth import evaluate, report, train
    from marker_depth.data import digest, write, read
    from marker_depth.network import SCALE
    from marker_depth.train import checkpoint, folder
    for mod in (train, report):
        monkeypatch.setattr(mod, "RUN", tmp_path)
    for mod in (evaluate, report):
        monkeypatch.setattr(mod, "REPORT", tmp_path / "results")
    write(tmp_path / "plan.json", {})
    monkeypatch.setattr(report,"prepared",lambda _: [dict(case="c",series="ring_stent")])
    seeds = list(train.SEEDS)
    arms = ["E", "F"]
    for arm in arms:
        for seed in seeds:
            path = folder(arm,seed)
            cfg = dict(code=train.source_hashes(), arm=arm, seed=seed, plan=digest(tmp_path / "plan.json"),
                       scale=SCALE, smoke=False, validation=False, micro=4, init="equal", dtype="bf16")
            write(path / "config.json", cfg)
            for epoch in range(1,81):
                step = epoch * 66
                write(path / f"epoch_{epoch:04d}.json", dict(draws=train.draw_hash(seed, epoch),
                                                           epoch=epoch, step=step, views=858))
                if epoch % 10 == 0:
                    p = checkpoint(path,epoch)
                    torch.save(dict(config=cfg, step=step, epoch=epoch), p)
                    write(p.with_suffix(".json"),dict(sha256=digest(p), step=step))
            mode = "gt" if arm=="E" else "off"
            records = [dict(case="c", series="ring_stent", view=i, fg_sse=.001 if arm=="E" else .1,
                            fg_n=2, body_sae=0, body_sse=0, body_n=1, full_sse=.1, n=3,
                            bg_sae=0, body_dice=1.) for i in range(30)]
            patients = report.patients(records)
            write(evaluate.output_path(arm,seed,mode),dict(arm=arm, seed=seed, mode=mode, patients=patients,
                  views=records, metrics=report.means(patients), checkpoint=digest(checkpoint(path))))
    assert not report.summarize(arms,seeds[:1],save=False)["recommend"]
    report.summarize(arms,seeds)
    report.verify(arms,seeds)
    assert read(report.REPORT / "summary.json")["recommend"]
    p = folder("E",4101) / "epoch_0003.json"
    write(p, dict(read(p),draws=["tampered"]))
    with pytest.raises(ValueError):
        report.verify(arms,seeds)


def test_diagnostic_fallbacks_are_counted():
    from marker_depth.evaluate import prompt_quality
    xy = torch.tensor([[[1., 5.], [3., 8.]],[[0., 3.], [5., 2.]]])
    bad = xy.flip(1).clone()
    bad[1,0,0] = float("nan")
    records, summary = prompt_quality(bad, xy)
    assert summary["fallback_count"] == 1 and records[1]["endpoint_error_px"] is None
    assert summary["median_px"] == 0 and summary["p95_px"] == 0
    assert prompt_quality(None, xy)[1]["fallback_count"] == 2


def test_diagnostics_never_replace_primary_records():
    from marker_depth.evaluate import output_path
    main = output_path("E", 4101, "gt")
    diag = output_path("E", 4101, "gt", diagnostics=True)
    assert main != diag and "diagnostics" in diag.parts
