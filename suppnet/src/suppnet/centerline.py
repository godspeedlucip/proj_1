import heapq
import math

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def speed_map(image,cfg):
    a=np.asarray(image,float)
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError("expected a finite grayscale image")
    if cfg.get("dark_vessel",False):
        a=-a
    a=gaussian_filter(a,cfg.get("speed_sigma",1.))
    lo,hi=np.quantile(a,[.05,.995])
    return cfg.get("min_speed",.08)+np.clip((a-lo)/max(hi-lo,1e-8),0,1)**cfg.get("speed_power",2)


def arrivals(speed,start,goal):
    """First-order upwind solution of |grad T|=1/speed on a four-neighbor grid."""
    h,w=speed.shape
    t=np.full((h,w),np.inf)
    done=np.zeros((h,w),bool)
    t[start]=0.
    pq=[(0.,*start)]
    goal_time=np.inf
    while pq:
        value,y,x=heapq.heappop(pq)
        if done[y,x]:
            continue
        if value>goal_time+4/min(speed[goal],speed[start]):
            break
        done[y,x]=True
        if (y,x)==goal:
            goal_time=value
        for i,j in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if not (0<=i<h and 0<=j<w) or done[i,j] or speed[i,j]<=0:
                continue
            l=min(t[i,k] if 0<=k<w and done[i,k] else np.inf for k in (j-1,j+1))
            v=min(t[k,j] if 0<=k<h and done[k,j] else np.inf for k in (i-1,i+1))
            a,b=sorted((l,v))
            f=1/speed[i,j]
            c=a+f if b-a>=f else (a+b+math.sqrt(max(0,2*f*f-(b-a)**2)))/2
            if c<t[i,j]:
                t[i,j]=c
                heapq.heappush(pq,(c,i,j))
    if not done[goal]:
        raise ValueError("control point unreachable")
    return t


def descend(t,start_xy,end_xy):
    # Bilinear sampling of finite differences. Use an eight-neighbor fallback
    # where the gradient crosses an unvisited stencil or stalls.
    reachable=np.isfinite(t)
    filled=np.where(reachable,t,t[reachable].max()+10)
    gy,gx=np.gradient(filled)
    h,w=t.shape
    p=np.array(end_xy,float)
    start=np.asarray(start_xy,float)
    path=[p]
    for _ in range(4*t.size):
        if np.linalg.norm(p-start)<=1.2:
            return np.array([*path,start])[::-1]
        x,y=p
        grads=np.array([map_coordinates(g,[[y],[x]],order=1,mode="nearest")[0] for g in (gx,gy)])
        q=np.clip(p-.75*grads/max(np.linalg.norm(grads),1e-9),[0,0],[w-1,h-1])
        value=lambda pt: map_coordinates(filled,[[pt[1]],[pt[0]]],order=1,mode="nearest")[0]
        if value(q)>=value(p)-1e-7:
            x,y=np.floor(p+.5).astype(int)
            nodes=[(t[i,j],j,i) for i in range(max(0,y-1),min(h,y+2)) for j in range(max(0,x-1),min(w,x+2))]
            tt,j,i=min(nodes)
            if not tt<value(p)-1e-7:
                raise ValueError("FMM backtrace stalled")
            q=np.array([j,i],float)
        path.append(q); p=q
    raise ValueError("FMM backtrace iteration limit")


def trace_centerline(image,controls,cfg):
    points=np.asarray(controls,float)
    h,w=np.shape(image)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all()
            or np.any(points<0) or np.any(points>[w-1,h-1])):
        raise ValueError("invalid control points")
    speed=speed_map(image,cfg)
    out=[]
    for a,b in zip(points[:-1],points[1:]):
        start,goal=[tuple(np.floor(p[::-1]+.5).astype(int)) for p in (a,b)]
        if start==goal:
            if not np.array_equal(a,b):
                out.append(np.array([a,b]))
            continue
        t=arrivals(speed,start,goal)
        segment=descend(t,a,b)
        chord=np.linalg.norm(a-b)
        route=np.linalg.norm(np.diff(segment,axis=0),axis=1).sum()
        if route>cfg.get("max_detour",2.5)*chord:
            raise ValueError("suspected path jump: long detour")
        out.append(segment)
    if not out:
        raise ValueError("duplicate controls")
    return np.concatenate([out[0],*(p[1:] for p in out[1:])],axis=0)
