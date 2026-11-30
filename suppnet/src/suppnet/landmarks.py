import numpy as np
from scipy.ndimage import maximum_filter
import torch
from torch import nn
import torch.nn.functional as F


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(min(4,b),b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(min(4,b),b),nn.ReLU())


class Hourglass(nn.Module):
    def __init__(self,width):
        super().__init__()
        widths=[width*2**i for i in range(4)]
        self.down=nn.ModuleList(block(widths[max(0,i-1)],c) for i,c in enumerate(widths))
        self.up=nn.ModuleList(block(a+b,b) for a,b in zip(widths[:0:-1],widths[-2::-1]))

    def forward(self,x):
        all_=[]
        for i,enc in enumerate(self.down):
            x=enc(F.max_pool2d(x,2) if i else x)
            all_.append(x)
        for u,v in zip(self.up,all_[-2::-1]):
            x=u(torch.cat([F.interpolate(x,v.shape[-2:],mode="bilinear",align_corners=False),v],dim=1))
        return x


class StackedHourglass(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.stem=block(1,width)
        self.stacks=nn.ModuleList([Hourglass(width),Hourglass(width)])
        self.bridge=nn.Conv2d(width,width,1)
        self.head=nn.Conv2d(width,2,1)

    def forward(self,image):
        s=self.stem(image)
        x=self.stacks[0](s)
        return self.head(self.stacks[1](s+self.bridge(x))).sigmoid()


def build_ll_targets(points,resize_transform,shape=(256,256),sigma=5):
    y,x=np.ogrid[:shape[0],:shape[1]]
    maps=np.zeros((2,*shape),np.float32)
    weights=np.full_like(maps,.7)
    for k,group in enumerate(points):
        for px,py in (resize_transform.forward(group) if resize_transform is not None and len(group) else group):
            d2=(x-px)**2+(y-py)**2
            maps[k]=np.maximum(maps[k],np.exp(-d2/(2*sigma*sigma)))
            weights[k][d2<=(3*sigma)**2]=1
    return maps,weights


def ll_loss(pred,gt,w):
    return ((pred*w-gt)**2).mean()


def ll_lr(epoch,initial):
    return initial*.9**(epoch//10)


def decode_landmarks(heatmaps,transform,cfg):
    main,lesions=[],[]
    for i,output in enumerate((main,lesions)):
        h=np.asarray(heatmaps[i])
        mx=maximum_filter(h,size=3)
        candidates=np.argwhere((h==mx)&(h>=cfg.get("peak_thresh",.2)))
        distances=(cfg.get("main_peak_distance",150),cfg.get("lesion_peak_distance",10))
        grid=[]
        for _,y,x in sorted((-h[y,x],y,x) for y,x in candidates):
            p=np.array([x,y],float)
            if all(np.linalg.norm(p-q)>=distances[i] for q in grid):
                grid.append(p)
                if len(grid)>=cfg.get("max_peaks",8):
                    break
        output.extend(transform.inverse(grid) if grid and transform is not None else grid)
    main.sort(key=lambda p:(p[1],p[0]))
    if main:
        lesions.sort(key=lambda p:np.linalg.norm(p-main[0]))
    return dict(main=np.asarray(main).reshape(-1,2),lesions=np.asarray(lesions).reshape(-1,2),
                needs_manual=len(main)!=2,paired_lesions=len(lesions)%2==0)
