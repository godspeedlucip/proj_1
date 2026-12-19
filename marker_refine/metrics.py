"""Full-frame metrics. Ground truth is used exclusively for scoring here."""
from collections import defaultdict
import numpy as np
import torch

CUTOFF = .015
RADIUS = int(np.ceil(np.linalg.norm(np.array([.7,.7,1.])/2)*1200/(765*.15)+3*.55))


def to_mm(d):
    """Batched GPU equivalent of the project's detector-only attenuation_to_path."""
    h,w = d.shape[-2:]
    a = d[:,0]
    mask = a>=CUTOFF
    z = torch.where(mask,a/.1505,0.)
    r = a
    yy = torch.arange(h,device=d.device)[None,:,None]
    xx = torch.arange(w,device=d.device)[None,None,:]
    for _ in range(2):
        peak,k = r.flatten(1).max(1)
        y,x = (k//w)[:,None,None],(k%w)[:,None,None]
        dist = (xx-x).square()+(yy-y).square()
        r = torch.where(dist <= (2*RADIUS)**2,0.,r)
        z = torch.where((dist<=RADIUS**2)&(peak[:,None,None]>=CUTOFF),z*(.1505/1.1103),z)
    return z[:,None]


def away(points,h,w):
    y = torch.arange(h,device=points.device)[None,None,:,None]
    x = torch.arange(w,device=points.device)[None,None,None,:]
    return (((x-points[:,:,0,None,None]).square()+(y-points[:,:,1,None,None]).square())>12**2).all(1,keepdim=True)


def dice(a,b):
    axes = (1,2,3)
    return 2.*(a&b).sum(axes)/(a.sum(axes)+b.sum(axes)).clamp_min(1)


NAMES = ['body_dice','mask_dice','core_dice','precision','recall','depth_dice',
         'full_sse','fg_sse','fg_sae','mm_sse','mm_sae','body_mm_sse','fg_n','body_n']


def view_stats(q,z,threshold,y,d,mm,marker,interior):
    axes = (1,2,3)
    pred = q >= threshold
    tp = (pred & y).sum(axes)
    body = y & ~marker
    delta = z-d
    error_mm = to_mm(z)-mm
    return torch.stack([
        dice(pred & ~marker,body),dice(pred,y),dice(pred & interior,y & interior),
        tp/pred.sum(axes).clamp_min(1),tp/y.sum(axes).clamp_min(1),dice(z>=CUTOFF,y),
        delta.square().sum(axes),(delta.square()*y).sum(axes),(delta.abs()*y).sum(axes),
        (error_mm.square()*y).sum(axes),(error_mm.abs()*y).sum(axes),
        (error_mm.square()*body).sum(axes),y.sum(axes),body.sum(axes)],dim=1)


def by_case(rows,n_pixels=1056**2,expected=30):
    """Within patient, mean per-view overlap and pool pixel errors across views."""
    groups = defaultdict(list)
    for r in rows:
        groups[r['case'],r['series'],r['arm'],r['seed']].append(r)
    result = []
    for (case,series,arm,seed),rr in sorted(groups.items()):
        assert len(rr) == len({r['angle'] for r in rr}) == expected
        stats = {k:sum(float(v[k]) for v in rr) for k in NAMES}
        item = dict(case=case,series=series,arm=arm,seed=seed)
        item.update({k:stats[k]/expected for k in NAMES[:6]})
        for name,num,den in [('full_mse','full_sse',expected*n_pixels),
                             ('fg_mse','fg_sse',stats['fg_n']),('fg_mae','fg_sae',stats['fg_n']),
                             ('mm_mse','mm_sse',stats['fg_n']),('mm_mae','mm_sae',stats['fg_n']),
                             ('body_mm_mse','body_mm_sse',stats['body_n'])]:
            item[name] = stats[num]/den
        result.append(item)
    return result
