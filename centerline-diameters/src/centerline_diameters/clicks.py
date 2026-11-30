import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from .geometry import arc_points


def sample_initial_clicks(sample,rng,config):
    tips=sample.tips if rng.integers(2)==0 else sample.tips[::-1]
    clicks=[(i,*p) for i,p in enumerate(tips)]
    n=int(config.get("nmax",10))
    k=np.arange(n)
    if n<1:
        raise ValueError("nmax must be positive")
    weights=config.get("gamma",.7)**(k*(k-1)/2)
    for channel,m in [(2,sample.mask),(3,~sample.mask)]:
        count=int(rng.choice(k,p=weights/weights.sum()))
        yx=np.argwhere(m)
        if channel==3 and sample.other.any() and config.get("prefer_other",True):
            yx=np.argwhere(sample.other & m) if (sample.other & m).any() else yx
        for i in rng.choice(len(yx),min(len(yx),count),replace=False):
            y,x=yx[i]
            clicks.append((channel,float(x),float(y)))
    return clicks,tips


def encode_clicks(clicks,shape,radius=3):
    y,x=np.ogrid[:shape[0],:shape[1]]
    maps=np.zeros((4,*shape),np.float32)
    for channel,px,py in clicks:
        if channel not in range(4) or not np.isfinite([px,py]).all():
            raise ValueError("invalid click")
        maps[channel][(x-px)**2+(y-py)**2<=radius**2]=1
    return maps


def deepest(region):
    if not region.any():
        return 0.,None
    d=distance_transform_edt(np.pad(region,1))[1:-1,1:-1]
    y,x=np.unravel_index(d.argmax(),d.shape)
    return float(d[y,x]),(float(x),float(y))


def sample_training_click(prediction,targets,config):
    k=config.get("sample_count",127)
    p,g=(arc_points(obj["points"],k) for obj in (prediction,targets))
    a=cKDTree(g).query(p)[0]; b=cKDTree(p).query(g)[0]
    pos,neg=config.get("positive_threshold",3),config.get("negative_threshold",7)
    gt=np.asarray(targets["mask"]).squeeze().astype(bool)
    x,y=p[a.argmax()]
    ix,iy=np.floor([x+.5,y+.5]).astype(int)
    if a.max()>b.max() and a.max()>neg and (not (0<=ix<gt.shape[1] and 0<=iy<gt.shape[0]) or not gt[iy,ix]):
        return 3,float(x),float(y)
    if b.max()>pos:
        return 2,*map(float,g[b.argmax()])
    mode=config.get("width_region","inside")
    if mode not in ("inside","outside"):
        raise ValueError("width_region must be inside or outside")
    allowed=gt if mode=="inside" else ~gt
    if not allowed.any():
        return None
    truth=targets.get("distance")
    if truth is None:
        truth=distance_transform_edt(np.pad(gt,1))[1:-1,1:-1]
    observed=np.asarray(prediction["distance"]).squeeze()
    error=(observed-np.asarray(truth).squeeze())**2
    y,x=np.unravel_index(np.where(allowed,error,-1).argmax(),gt.shape)
    return (3,float(x),float(y)) if error[y,x]>1e-10 else None
