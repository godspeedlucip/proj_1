"""Supplementary geometry-only endpoint robustness using the exact same final weights."""
import csv
import json
import time
import numpy as np
import torch

from . import cohort as c
from .cli import SEEDS
from .evaluate import OUT,TestViews,Frozen,local_inputs,network,refine,csv_write
from .metrics import view_stats,away,NAMES,by_case
from .report import means,paired


@torch.inference_mode()
def run(device):
    start = time.monotonic()
    records = c.read(OUT/'evaluation.json')
    assert c.digest(OUT/'views.csv')==records['views_sha256']
    rows = c.rows('test')
    coords = c.read(OUT/'coordinates.json')
    assert len(rows)==len(coords)==2430
    scout = Frozen('off',device)
    nets = {s:network(device,'geometry',s) for s in SEEDS}
    gen = torch.Generator(device=device).manual_seed(20261214)
    extra = []
    idx = 0
    for batch in torch.utils.data.DataLoader(TestViews(rows),batch_size=6,pin_memory=True,num_workers=6):
        x,y,d,mm,mk = [a.to(device,non_blocking=True) for a in batch]
        meta = coords[idx:idx+len(x)]
        assert all((r['case'],r['angle'])==(v['case'],v['angle']) for r,v in zip(rows[idx:],meta))
        gt = x.new_tensor([r['gt'] for r in meta])
        pred = x.new_tensor([r['pred'] for r in meta])
        noisy = gt+2*torch.randn(gt.shape,device=device,generator=gen)
        q,z = scout(x)
        xy,inputs = local_inputs(x,q,z)
        assert xy.tolist()==[r['origin'] for r in meta]
        core = away(gt,c.N,c.N)
        values = {}
        for seed,net in nets.items():
            for name,p in [('replay',gt),('phase1',pred),('jitter2',noisy),('disabled',torch.zeros_like(gt))]:
                mode = 'off' if name=='disabled' else 'geometry'
                u,v = refine(net,mode,inputs,xy,p,q,z)
                values['geometry_'+name,seed]=view_stats(u,v,.5,y,d,mm,mk,core)
        scores = torch.stack(list(values.values())).cpu().numpy()
        assert np.isfinite(scores).all()
        for i,r in enumerate(meta):
            for j,(arm,seed) in enumerate(values):
                extra.append(dict(case=r['case'],series=r['series'],angle=r['angle'],
                                  arm=arm,seed=seed,**dict(zip(NAMES,scores[j,i]))))
        idx += len(x)
        if idx%300==0 or idx==len(rows):
            print('Replayed',idx,round(time.monotonic()-start,1),'s',flush=True)
    assert len(extra)==2430*12
    csv_write(OUT/'geometry_diagnostics_views.csv',extra)
    patients=by_case(extra)
    with (OUT/'views.csv').open() as f:
        patients.extend(by_case([r for r in csv.DictReader(f) if r['arm'] in ['geometry','off','points','pair']]))
    names=sorted({r['arm'] for r in patients})
    series=sorted({r['case'] for r in patients})
    result={};arrays={}
    for name in names:
        subset=[r for r in patients if r['arm']==name]
        result[name]=means(subset)
        arrays[name]=np.array([np.mean([r['body_dice'] for r in subset if r['case']==k]) for k in series])
    np.testing.assert_allclose(arrays['geometry_replay'],arrays['geometry'],atol=1e-7,rtol=0)
    draws=np.random.default_rng(20261214).integers(0,81,(10000,81))
    comparisons={}
    for a,b in [('geometry_phase1','off'),('geometry_jitter2','off'),('geometry','geometry_disabled'),
                ('geometry','points'),('geometry','pair'),('geometry','off')]:
        comparisons[a+' minus '+b]=paired(arrays[a]-arrays[b],draws)
    csv_write(OUT/'geometry_diagnostics_patients.csv',patients)
    c.write(OUT/'geometry_diagnostics.json',dict(metrics=result,paired_body_dice=comparisons,exploratory=True))
    print(comparisons,flush=True)
