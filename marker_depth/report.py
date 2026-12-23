"""Patient-weighted comparisons with paired bootstrap sampling of whole patients."""
from collections import defaultdict
import math
import numpy as np
import torch

from .data import REPORT, RUN, digest, prepared, read, write
from .evaluate import output_path
from .network import NO_POINTS, SCALE
from .train import SEEDS, STEPS, EPOCHS, checkpoint, draw_hash, folder, source_hashes

HISTORICAL_RMSE = 0.09069749885307987
METRICS = ("fg_mse", "body_mse", "full_mse", "body_mae", "bg_mae", "body_dice")


def patients(views):
    grouped = defaultdict(list)
    for row in views:
        grouped[row["case"]].append(row)
    result = {}
    for case, rows in sorted(grouped.items()):
        if (len(rows) != 30 or {r["view"] for r in rows} != set(range(30))
                or len({r["series"] for r in rows}) != 1):
            raise ValueError(f"incomplete or duplicated views for {case}")
        def total(key):
            return math.fsum(r[key] for r in rows)
        result[case] = dict(series=rows[0]["series"], fg_mse=total("fg_sse")/total("fg_n"),
                            full_mse=total("full_sse")/total("n"), body_mse=total("body_sse")/total("body_n"),
                            body_mae=total("body_sae")/total("body_n"),
                            bg_mae=total("bg_sae")/(total("n")-total("fg_n")),
                            body_dice=total("body_dice")/30)
    return result


def aggregate(groups):
    if not groups or not groups[0] or any(g.keys() != groups[0].keys() for g in groups):
        raise ValueError("unmatched patient sets")
    result = {}
    for case in groups[0]:
        if len({g[case]["series"] for g in groups}) != 1:
            raise ValueError(f"unmatched series {case}")
        item = {k: math.fsum(g[case][k] for g in groups)/len(groups) for k in METRICS}
        result[case] = dict(item, series=groups[0][case]["series"])
    return result


def metric(key, data):
    value = np.mean(data, axis=-1)
    return np.sqrt(value) if key.endswith("_mse") else value


def means(group):
    return {k.replace("_mse", "_rmse"): float(metric(k, [v[k] for v in group.values()])) for k in METRICS}


def compare(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("unmatched patients")
    cases = sorted(a)
    idx = np.random.default_rng(20261214).integers(0, len(cases), size=(10000, len(cases)))
    result = {}
    for key in METRICS:
        x, y = [np.array([data[c][key] for c in cases]) for data in (a,b)]
        delta = metric(key, x[idx]) - metric(key, y[idx])
        result[key.replace("_mse","_rmse")] = dict(delta=float(metric(key,x)-metric(key,y)),
                                                  ci95=np.quantile(delta, [.025,.975]).tolist())
        if key == "fg_mse":
            result.update(wins=int((x<y).sum()), ties=int((x==y).sum()), losses=int((x>y).sum()))
    return result


def score(arm, seed, cohorts):
    path = checkpoint(folder(arm,seed))
    mode = "off" if arm in NO_POINTS else "gt"
    rec = read(output_path(arm, seed, mode))
    group = patients(rec["views"])
    if ((rec["arm"], rec["seed"], rec["mode"]) != (arm, seed, mode)
            or rec["checkpoint"] != digest(path) or group != rec["patients"] or means(group) != rec["metrics"]
            or {k: v["series"] for k,v in group.items()} != cohorts):
        raise ValueError(f"unverified score {arm} {seed}")
    return group


def summarize(arms, seeds, save=True):
    cohorts = {r["case"]: r["series"] for r in prepared("test")}
    raw = {arm: [score(arm,s,cohorts) for s in seeds] for arm in arms}
    groups = {arm: aggregate(v) for arm,v in raw.items()}
    result = dict(seeds=seeds, arms=arms, metrics={k: means(g) for k,g in groups.items()},
                  per_seed={a:{str(s):means(g) for s,g in zip(seeds,v)} for a,v in raw.items()},
                  historical_gt_rmse=HISTORICAL_RMSE, missing_seeds=sorted(set(SEEDS)-set(seeds)),
                  comparisons={}, marker_effect="incomplete", recommend=False)
    for a,b in ("EF","AT","BA","CB","DB","ED","EC","EG","HE","EJ"):
        if a not in raw or b not in raw:
            continue
        pair = compare(groups[a], groups[b])
        result["comparisons"][a+"-"+b] = pair
        if a+b != "EF":
            continue
        pair["per_seed"] = {str(s):compare(x,y) for s,x,y in zip(seeds,raw[a],raw[b])}
        for series in ("stent5", "w_stent"):
            subset = [{c:v for c,v in groups[k].items() if v["series"] == series} for k in (a,b)]
            if subset[0]:
                pair[series] = compare(*subset)
        lo,hi = pair["fg_rmse"]["ci95"]
        if sorted(seeds) == list(SEEDS):
            result["marker_effect"] = "improved" if hi < 0 else ("worse" if lo > 0 else "uncertain")
        result["within_5_percent"] = means(groups["E"])["fg_rmse"] <= HISTORICAL_RMSE * 1.05
        result["quality_screen"] = (pair["body_dice"]["delta"] >= 0 and pair["body_mae"]["delta"] <= 0
                                    and pair["bg_mae"]["delta"] <= 0)
        result["recommend"] = (result["marker_effect"] == "improved" and result["within_5_percent"]
                               and result["quality_screen"])
    if save:
        write(REPORT / "summary.json", result)
        print(result["metrics"], result["marker_effect"], REPORT / "summary.json")
    else:
        return result


def verify(arms, seeds):
    prepared("train")
    plan = digest(RUN / "plan.json")
    code = source_hashes()
    for seed in seeds:
        configs = {}
        for arm in arms:
            path = folder(arm,seed)
            cfg = read(path / "config.json")
            configs[arm] = cfg
            if (cfg["code"] != code or cfg["plan"] != plan or cfg["seed"] != seed or cfg["arm"] != arm
                    or cfg["scale"] != SCALE or cfg["smoke"] or cfg["validation"]):
                raise ValueError(path)
            expected = [checkpoint(path,i) for i in range(10, EPOCHS+1, 10)]
            if sorted(path.glob("checkpoint_*.pt")) != expected:
                raise ValueError(f"incomplete checkpoint sequence {path}")
            for epoch in range(1,EPOCHS+1):
                row = read(path / f"epoch_{epoch:04d}.json")
                if (row["draws"] != draw_hash(seed,epoch) or row["views"] != 858
                        or row["epoch"] != epoch or row["step"] != STEPS*epoch):
                    raise ValueError((path, epoch))
                if epoch % 10 == 0:
                    p = checkpoint(path,epoch)
                    state = torch.load(p, map_location="cpu", weights_only=True)
                    if (state["epoch"] != epoch or state["step"] != row["step"] or state["config"] != cfg
                            or digest(p) != read(p.with_suffix(".json"))["sha256"]):
                        raise ValueError(p)
                    del state
        for a,b in ("EF","AB"):
            if a in arms and b in arms and any(configs[a][k] != configs[b][k] for k in ("init","micro","dtype")):
                raise ValueError(f"unpaired initialization or compute settings {a}/{b}")
    result = summarize(arms,seeds,save=False)
    if result != read(REPORT / "summary.json"):
        raise ValueError("summary mismatch")
    print("Verified all requested runs, view records, patient summaries and paired intervals")
