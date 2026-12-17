"""Summaries with paired resampling at the patient level."""
from collections import defaultdict
import csv
import math
import numpy as np

from . import cohort as c
from .cli import SEEDS, ARMS
from .evaluate import OUT,LEGACY,EXTRA,csv_write
from .metrics import by_case

METRICS = ('body_dice','mask_dice','core_dice','precision','recall','depth_dice',
           'full_mse','fg_mse','fg_mae','mm_mse','mm_mae','body_mm_mse')


def means(records):
    out = {k:float(np.mean([r[k] for r in records])) for k in METRICS}
    for k in METRICS:
        if k.endswith('_mse'):
            out[k[:-3]+'rmse'] = math.sqrt(out[k])
    return out


def paired(vals, draws):
    diff = vals.mean()
    lower,upper = np.percentile(vals[draws].mean(1),[2.5,97.5])
    return dict(delta=float(diff),lower=float(lower),upper=float(upper),
                wins=int((vals>0).sum()),losses=int((vals<0).sum()),ties=int((vals==0).sum()))


def summarize():
    audit = c.read(OUT/'evaluation.json')
    assert c.digest(OUT/'views.csv') == audit['views_sha256']
    with (OUT/'views.csv').open() as file:
        scores = by_case(list(csv.DictReader(file)))
    csv_write(OUT/'seed_patient.csv',scores)
    per_seed = []
    patients = []
    table = []
    all_arms = LEGACY + ARMS + EXTRA
    cases = sorted({r['case'] for r in scores})
    assert len(cases)==81
    for arm in all_arms:
        subset = [r for r in scores if r['arm']==arm]
        seeds = [0] if arm in LEGACY else SEEDS
        for s in seeds:
            rs = [r for r in subset if int(r['seed'])==s]
            assert sorted(r['case'] for r in rs)==cases
            per_seed.append(dict(arm=arm,seed=s,**means(rs)))
        grouped = defaultdict(list)
        for r in subset:
            grouped[r['case']].append(r)
        rr = [dict(case=k,series=grouped[k][0]['series'],arm=arm,**means(grouped[k])) for k in cases]
        patients.extend(rr)
        for series in ('all','stent5','w_stent'):
            sub = rr if series=='all' else [r for r in rr if r['series']==series]
            table.append(dict(arm=arm,series=series,n=len(sub),**means(sub)))
    csv_write(OUT/'patient.csv',patients)
    csv_write(OUT/'seed.csv',per_seed)
    csv_write(OUT/'summary.csv',table)
    pairs = [('pair','off'),('points','off'),('geometry','off'),('pair','geometry'),('pair','points'),
             ('pair','pair_disabled'),('pair_phase1','off'),('pair_jitter2','off'),
             ('pair','legacy_on'),('pair','legacy_off'),('off','legacy_off'),('legacy_on','legacy_off')]
    diffs = []
    for series in ('all','stent5','w_stent'):
        subset = patients if series=='all' else [p for p in patients if p['series']==series]
        n = len(subset)//len(all_arms)
        draws = np.random.default_rng(20261214).integers(0,n,size=(10000,n))
        for a,b in pairs:
            for key in ('body_dice','mask_dice','core_dice','fg_mse','mm_mse','depth_dice'):
                x,y = [np.array([r[key] for r in subset if r['arm']==k]) for k in (a,b)]
                assert len(x)==len(y)==n
                diffs.append(dict(series=series,n=n,arm=a,reference=b,metric=key,**paired(x-y,draws)))
    csv_write(OUT/'paired.csv',diffs)
    errors = np.array([r['mean_nearest_error_px'] for r in c.read(OUT/'coordinates.json')])
    c.write(OUT/'summary.json',dict(summaries=table,seeds=per_seed,paired=diffs,
            phase1_mean_error_px=float(errors.mean()),phase1_p95_px=float(np.percentile(errors,95))))
    for r in table:
        if r['series']=='all':
            print(r['arm'],{k:round(r[k],8) for k in ('body_dice','mask_dice','core_dice','fg_rmse','mm_rmse')})
    print('Primary',diffs[0])
