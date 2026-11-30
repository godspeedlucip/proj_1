import torch
from torch import nn
import torch.nn.functional as F
from .landmarks import block


class Inception(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.paths=nn.ModuleList(nn.Conv2d(c,c//4,k,padding=k//2) for k in (1,3,5))
        self.pool=nn.Conv2d(c,c-3*(c//4),1)
        self.norm=nn.GroupNorm(4,c)

    def forward(self,x):
        return F.relu(self.norm(torch.cat([*(m(x) for m in self.paths),self.pool(F.max_pool2d(x,3,1,1))],1)))


class Gate(nn.Module):
    def __init__(self,ch,gate):
        super().__init__()
        self.a=nn.Conv2d(ch,ch//2,1)
        self.b=nn.Conv2d(gate,ch//2,1)
        self.c=nn.Conv2d(ch//2,1,1)
        self.decode=block(ch+gate,ch)

    def forward(self,x,g):
        g=F.interpolate(g,x.shape[-2:],mode="bilinear",align_corners=False)
        w=self.c(F.relu(self.a(x)+self.b(g))).sigmoid()
        return self.decode(torch.cat((x*w,g),1))


class SuPPNet(nn.Module):
    def __init__(self,width=64,fusion="parallel"):
        super().__init__()
        if width<4 or width%4 or fusion not in {"parallel","pixel_guided","pixel_only","no_pixel"}:
            raise ValueError("width must be a multiple of four; unknown fusion")
        self.fusion=fusion
        widths=[width,2*width,4*width,8*width]
        self.enc=nn.ModuleList(nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),Inception(b))
                               for a,b in zip((1,*widths[:-1]),widths))
        self.gates=nn.ModuleList(Gate(a,b) for a,b in zip(widths[-2::-1],widths[:0:-1]))
        q=width
        self.sub=nn.ModuleList(nn.Conv2d(ch,q,1) for ch in widths[::-1])
        if fusion!="no_pixel":
            self.pixel=nn.ModuleList(nn.Sequential(nn.Conv2d(ch,q,1),nn.ConvTranspose2d(q,q,2**i,2**i))
                                     for i,ch in zip((3,2,1,0),widths[::-1]))
            self.pix_aux=nn.ModuleList(nn.Conv2d(q,1,1) for _ in range(3))
        self.sub_aux=nn.ModuleList(nn.Conv2d(q,2,1) for _ in range(3))
        if fusion!="no_pixel":
            self.pix_final=nn.Sequential(block(4*q,q),nn.Conv2d(q,1,1))
        self.sub_project=nn.Conv2d(4*q,q,1)
        self.sub_residual=block(q,q)
        self.sub_final=nn.Conv2d(q,2,1)

    def forward(self,patch):
        size=patch.shape[-2:]
        xs=[]
        x=patch
        for i,enc in enumerate(self.enc):
            x=enc(F.max_pool2d(x,2) if i else x)
            xs.append(x)
        ft=[x]
        for a,gate in zip(xs[-2::-1],self.gates):
            ft.append(gate(a,ft[-1]))
        def align(x):
            return F.interpolate(x,size,mode="bilinear",align_corners=False)
        pixel=[align(m(x)) for m,x in zip(self.pixel,ft)] if self.fusion!="no_pixel" else []
        sub=[align(m(x)) for m,x in zip(self.sub,ft)]
        if self.fusion=="pixel_guided":
            sub=[a+b for a,b in zip(sub,pixel)]
        if self.fusion=="pixel_only":
            sub=pixel
        pf=[*(m(x) for m,x in zip(self.pix_aux,pixel)),self.pix_final(torch.cat(pixel,1))] if pixel else []
        sp=self.sub_project(torch.cat(sub,1))
        sf=self.sub_final(sp+self.sub_residual(sp))
        return pf,[*(m(x) for m,x in zip(self.sub_aux,sub)),sf]
