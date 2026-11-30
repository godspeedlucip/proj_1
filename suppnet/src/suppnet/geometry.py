from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree


def arc(points,n=None):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or len(p)<2:
        raise ValueError("invalid centerline")
    d=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    keep=np.r_[True,np.diff(d)>1e-8]
    if d[-1]<1e-7:
        raise ValueError("degenerate centerline")
    s=np.linspace(0,d[-1],n if n is not None else max(2,1+round(d[-1])))
    return s,np.column_stack([np.interp(s,d[keep],p[keep,i]) for i in range(2)])


@dataclass
class StripMap:
    xy: np.ndarray
    s: np.ndarray
    center: np.ndarray
    normal: np.ndarray

    def valid(self,shape):
        h,w=shape
        g=np.gradient(self.xy,axis=0)
        along=np.gradient(self.center,axis=0)
        unfolded=np.einsum("ijk,ik->ij",g,along)>0
        return unfolded & ((self.xy>=0)&(self.xy<=[w-1,h-1])).all(-1)

    def sample(self,image):
        return map_coordinates(image,self.xy[...,::-1].transpose(2,0,1),order=1,mode="constant",cval=0)

    def to_image(self,rows,cols):
        row,col=np.broadcast_arrays(rows,cols)
        if not np.isfinite(row).all() or not np.isfinite(col).all():
            raise ValueError("nonfinite strip coordinates")
        coords=np.stack((row,col))
        return np.stack([map_coordinates(self.xy[...,i],coords,order=1,mode="nearest") for i in range(2)],-1)

    def project(self,xy):
        """Nearest centerline segment, refined by orthogonality to the interpolated normal."""
        xy=np.atleast_2d(xy).astype(float)
        _,near=cKDTree(self.center).query(xy)
        origin=np.arange(len(self.center)-1)
        candidates=np.clip(near[:,None]+np.arange(-4,4)[None,:],origin[0],origin[-1])
        a,b=self.center[candidates],self.center[candidates+1]
        v=b-a
        frac=np.clip(((xy[:,None]-a)*v).sum(-1)/np.maximum(1e-9,(v*v).sum(-1)),0,1)
        c=a+frac[...,None]*v
        i=np.argmin(((c-xy[:,None])**2).sum(-1),axis=1)
        row=candidates[np.arange(len(xy)),i]+frac[np.arange(len(xy)),i]
        n=len(self.center)-1
        for _ in range(6):
            j=np.minimum(row.astype(int),n-1)
            f=row-j
            c=self.center[j]+f[:,None]*(self.center[j+1]-self.center[j])
            normal=self.normal[j]+f[:,None]*(self.normal[j+1]-self.normal[j])
            tangent=np.stack([normal[:,1],-normal[:,0]],1)
            error=((xy-c)*tangent).sum(1)
            ds=np.linalg.norm(self.center[j+1]-self.center[j],axis=1)
            row=np.clip(row+np.clip(error/np.maximum(ds,1e-6),-1,1),0,n)
        j=np.minimum(row.astype(int),n-1); f=row-j
        c=self.center[j]+f[:,None]*(self.center[j+1]-self.center[j])
        normal=self.normal[j]+f[:,None]*(self.normal[j+1]-self.normal[j])
        col=31+((xy-c)*normal).sum(1)/np.maximum(1e-8,(normal**2).sum(1))
        return np.column_stack((row,col))


def build_cpr(centerline_xy,cfg):
    s,p=arc(centerline_xy)
    sigma=cfg.get("centerline_sigma",1.5)
    if sigma>0:
        endpoints=p[[0,-1]].copy()
        p=gaussian_filter1d(p,sigma,axis=0,mode="nearest")
        p[[0,-1]]=endpoints
    v=np.gradient(p,axis=0)
    v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
    normal=np.stack((-v[:,1],v[:,0]),axis=1)
    return StripMap(p[:,None,:]+normal[:,None,:]*np.arange(-31,32)[None,:,None],s,p,normal)


def stitch(predictions,windows,length):
    sums=np.zeros((length,2),float)
    n=np.zeros((length,2),int)
    for p,w in zip(predictions,windows,strict=True):
        p=np.asarray(p)
        dest=slice(w.start,w.stop)
        good=np.isfinite(p)
        sums[dest]+=np.where(good,p,0)
        n[dest]+=good
    return np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
