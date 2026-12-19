"""Recompute the main comparisons from individual views and check training receipts."""
import csv
import hashlib
from collections import defaultdict
import numpy as np
import torch

from . import cohort as c
from .cli import ARMS,SEEDS,EPOCHS
from .evaluate import OUT,check_training
from .train import checkpoint,draw,run_path


def verify():
    check_training()
    records = c.read(OUT/'evaluation.json')
    assert records['manifest']==c.digest(c.MANIFEST)
    assert records['views_sha256']==c.digest(OUT/'views.csv')
    training = {}
    for s in SEEDS:
        exposure = np.zeros(8580,int)
        for epoch in range(1,EPOCHS+1):
            ix,flips = draw(s,epoch)
            exposure[ix] += 1
            for arm in ARMS:
                folder = run_path(arm,s)
                receipt = c.read(folder/'epochs'/f'{epoch:04d}.json')
                assert receipt['draw_sha256']==hashlib.sha256(ix.tobytes()+flips.tobytes()).hexdigest()
                if epoch%10==0:
                    state = torch.load(checkpoint(folder,epoch),map_location='cpu',weights_only=True,mmap=True)
                    assert state['epoch']==epoch and state['config']==c.read(folder/'config.json')
                    assert state['optimizer']['state'] and state['weights'] and state['ema']
                    if epoch==EPOCHS:
                        assert records['final_weights'][f'{arm}_{s}']==c.digest(checkpoint(folder))
        training[s] = dict(views_seen=int(exposure.sum()),unique_views=int((exposure>0).sum()),
                           min_draws=int(exposure.min()),max_draws=int(exposure.max()))
    table = c.read(OUT/'summary.json')
    with (OUT/'views.csv').open() as fh:
        data = list(csv.DictReader(fh))
    expected = {(r['case'],r['angle']) for r in c.rows('test')}
    assert len(data)==len(expected)*23
    recomputed = {}
    for row in table['summaries']:
        if row['series']!='all':
            continue
        arm = row['arm']
        by_person = defaultdict(list)
        selected = [r for r in data if r['arm']==arm]
        for s in ([0] if arm.startswith('legacy') else SEEDS):
            subset = [r for r in selected if int(r['seed'])==s]
            assert len(subset)==2430 and {(r['case'],int(r['angle'])) for r in subset}==expected
        for r in selected:
            by_person[r['case']].append([float(r[k]) for k in ('body_dice','mask_dice','mm_sse','fg_n','fg_sse')])
        raw = np.array([by_person[k] for k in sorted(by_person)])
        patient = raw.mean(1)
        recomputed[arm] = patient[:,0]
        for key,val in [('body_dice',patient[:,0].mean()),('mask_dice',patient[:,1].mean()),
                        ('mm_rmse',np.sqrt((patient[:,2]/patient[:,3]).mean())),
                        ('fg_rmse',np.sqrt((patient[:,4]/patient[:,3]).mean()))]:
            np.testing.assert_allclose(val,row[key],rtol=1e-10)
    primary = recomputed['pair'] - recomputed['off']
    boot = np.random.default_rng(20261214).choice(primary,(10000,81),replace=True).mean(1)
    lo,hi = np.quantile(boot,[.025,.975])
    item = table['paired'][0]
    np.testing.assert_allclose([primary.mean(),lo,hi],[item[k] for k in ('delta','lower','upper')],atol=1e-12)
    result = dict(draws=training,numbered_checkpoints=96,views_per_condition=len(expected),rows=len(data),
                  primary_delta=float(primary.mean()),bootstrap95=[float(lo),float(hi)],
                  patient_wins=int((primary>0).sum()),protocol_sha=c.digest(c.REPO/'protocol.md'))
    if (OUT/'protocol.md').is_file():
        assert c.digest(OUT/'protocol.md') == result['protocol_sha']
    c.write(OUT/'verified.json',result)
    print(result)


if __name__=='__main__':
    verify()
