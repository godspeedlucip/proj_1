import torch
from torch import nn
import torch.nn.functional as F


def conv(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),StableBatchNorm(b))


class StableBatchNorm(nn.BatchNorm2d):
    def forward(self,x):
        if self.training and x.numel()//x.shape[1]==1:
            return F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,False,self.momentum,self.eps)
        return super().forward(x)


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.a,self.b=conv(c,c),conv(c,c)

    def forward(self,x):
        return F.relu(x + self.b(F.relu(self.a(x))))


class Exchange(nn.Module):
    def __init__(self,widths,blocks):
        super().__init__()
        self.branches=nn.ModuleList(nn.Sequential(*(Block(c) for _ in range(blocks))) for c in widths)
        self.edges=nn.ModuleList(nn.ModuleList(
            nn.Identity() if i==j else conv(a,b,1) if j>i else nn.Sequential(
                *(nn.Sequential(conv(a if k==0 else b,b,3,2),nn.ReLU()) if k<i-j-1 else
                  conv(a if k==0 else b,b,3,2) for k in range(i-j)))
            for j,a in enumerate(widths)) for i,b in enumerate(widths))

    def forward(self,x):
        raw=[m(v) for m,v in zip(self.branches,x)]
        return [F.relu(sum(F.interpolate(m(v),size=raw[i].shape[-2:],mode="bilinear",align_corners=False)
                           if j>i else m(v) for j,(m,v) in enumerate(zip(row,raw))))
                for i,row in enumerate(self.edges)]


class HRNet18s(nn.Module):
    def __init__(self,width=18,blocks=2,count=33):
        super().__init__()
        self.count=count
        self.stem=nn.Sequential(conv(3+4+count+2,64 if width==18 else width,3,2),nn.ReLU(),
                                conv(64 if width==18 else width,width,3,2),nn.ReLU(),Block(width),Block(width))
        self.transitions=nn.ModuleList(conv(width*2**i,width*2**(i+1),3,2) for i in range(3))
        self.stages=nn.ModuleList(Exchange([width*2**i for i in range(n)],blocks) for n in (2,3,4))
        self.heads=nn.ModuleList(nn.Sequential(conv(width*15,width*2),nn.ReLU(),nn.Conv2d(width*2,n,1))
                                 for n in (count,1,1))

    def forward(self,image,click_maps,previous=None):
        b,_,h,w=image.shape
        if previous is None:
            previous=image.new_zeros(b,self.count+2,h,w)
        x=[self.stem(torch.cat([image,click_maps,previous],1))]
        for down,stage in zip(self.transitions,self.stages):
            x=stage(x+[F.relu(down(x[-1]))])
        features=torch.cat([F.interpolate(v,size=x[0].shape[-2:],mode="bilinear",align_corners=False) for v in x],1)
        a,d,m=[F.interpolate(head(features),size=(h,w),mode="bilinear",align_corners=False) for head in self.heads]
        return a,F.softplus(d),m


def feedback(outputs):
    c,d,m=outputs
    return torch.cat([m.sigmoid(),c.flatten(2).softmax(-1).reshape_as(c),d],1).detach()
