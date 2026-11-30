import numpy as np


def make_labels(coords,r=2,width=63,valid=None):
    coords=np.asarray(coords,float)
    left,right=coords.T
    valid=(np.ones(len(coords),bool) if valid is None else np.asarray(valid,bool)) & (left>=0) & (right<width) & (left<right)
    pixel=np.zeros((1,len(coords),width),np.float32)
    boundary=np.zeros((2,len(coords),width),np.float32)
    clipped=np.zeros((2,len(coords)),bool)
    for i in np.flatnonzero(valid):
        pixel[0,i,int(np.floor(left[i])):int(np.ceil(right[i]))+1]=1
        for j,y in enumerate(coords[i]):
            lo,hi=int(np.floor(y))-r,int(np.ceil(y))+r
            clipped[j,i]=lo<0 or hi>=width
            if np.isclose(y,round(y),atol=1e-7,rtol=0):
                boundary[j,i,round(y)]=1
            else:
                x=np.arange(max(lo,0),min(width-1,hi)+1)
                p=1/np.abs(x-y)
                boundary[j,i,x]=p/p.sum()
    return dict(pixel=pixel,boundary=boundary,coords=np.where(valid[:,None],coords,0).T.astype("float32"),
                valid=valid,clipped=clipped)
