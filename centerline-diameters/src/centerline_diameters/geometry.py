import numpy as np
from scipy.ndimage import distance_transform_edt
import torch


def arc_points(points, n):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("expected finite [N,2] x,y coordinates")
    cum = np.r_[0, np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    keep = np.r_[True,np.diff(cum)>0]
    return np.stack([np.interp(np.linspace(0,cum[-1],n),cum[keep],p[keep,j]) for j in range(2)],1)


def build_targets(mask, polyline_xy, tips_xy, count=33):
    mask = np.asarray(mask,bool)
    p = np.array(polyline_xy, dtype=float, copy=True)
    tips = np.asarray(tips_xy,float)
    a,b = p[[0,-1]],p[[-1,0]]
    if np.linalg.norm(b-tips) < np.linalg.norm(a-tips):
        p = p[::-1].copy()
    p[[0,-1]] = tips
    points = arc_points(p,count)
    h,w = mask.shape
    x,y = np.clip(np.floor(points+.5).astype(int),0,[w-1,h-1]).T
    hm = np.zeros((count,h,w),np.uint8)
    hm[np.arange(count),y,x] = 1
    distance = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    return dict(points=points, heatmaps=hm, index=y*w+x, distance=distance[None].astype("float32"),
                mask=mask[None].astype("float32"))


def decode_landmarks(logits):
    b,n,h,w = logits.shape
    p = logits.flatten(2).softmax(-1).reshape(b,n,h,w)
    return torch.stack((p.sum(-2)@torch.arange(w,device=p.device,dtype=p.dtype),
                        p.sum(-1)@torch.arange(h,device=p.device,dtype=p.dtype)), -1)


def paint(centerline_xy, distance_map, epsilon=3):
    d = np.maximum(0,np.asarray(distance_map).squeeze())
    h,w = d.shape
    p = np.asarray(centerline_xy)
    points = arc_points(p, max(2,1+int(np.ceil(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()*2))))
    mask = np.zeros((h,w),bool)
    radii = []
    for x,y in points:
        xa,xb = max(0,int(np.ceil(x-epsilon))),min(w,int(np.floor(x+epsilon))+1)
        ya,yb = max(0,int(np.ceil(y-epsilon))),min(h,int(np.floor(y+epsilon))+1)
        yy,xx=np.ogrid[ya:yb,xa:xb]
        r = float(d[ya:yb,xa:xb][(xx-x)**2+(yy-y)**2<=epsilon**2].max(initial=0))
        radii.append(r)
        if not r:
            continue
        xa,xb=max(0,int(np.ceil(x-r))),min(w,int(np.floor(x+r))+1)
        ya,yb=max(0,int(np.ceil(y-r))),min(h,int(np.floor(y+r))+1)
        yy,xx=np.ogrid[ya:yb,xa:xb]
        # Internal EDT reaches the first background pixel; exclude the disk boundary.
        mask[ya:yb,xa:xb] |= (xx-x)**2+(yy-y)**2 < r*r
    return mask, points, np.asarray(radii)


def restore_mask(centerline_xy, distance_map):
    return paint(centerline_xy, distance_map)[0]
