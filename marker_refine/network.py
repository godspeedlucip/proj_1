"""Native-resolution residual nnU-Net with optional endpoint conditioning."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

from .cohort import N

MODES = ('off', 'points', 'geometry', 'pair')
PROMPTS = 8


def marker_features(points, h, w, mode):
    """Coordinates are (x,y) in the local window. No resampling of fine struts.

    This 400_6 cohort has a fixed upright implant. Its marker centers are
    separated by 130 voxel intervals along z in the training acquisition.
    Phase is an approximate feature, never a hard occupancy rule.
    """
    if mode not in MODES:
        raise ValueError(mode)
    if mode == 'off':
        return points.new_zeros((len(points), PROMPTS, h, w))
    valid = (torch.isfinite(points).all((1,2)) & (points >= 0).all((1,2))
             & (points[...,0] < w).all(1) & (points[...,1] < h).all(1))
    p = torch.where(valid[:,None,None],points,torch.zeros_like(points)).float()
    p = torch.where((p[:,0,1] > p[:,1,1])[:,None,None], p.flip(1), p)
    span = p[:,1,1] - p[:,0,1]
    valid = valid & (span >= 20)
    y = torch.arange(h, device=p.device, dtype=p.dtype)[None,:,None]
    x = torch.arange(w, device=p.device, dtype=p.dtype)[None,None,:]
    y0, y1 = p[:,0,1,None,None], p[:,1,1,None,None]
    x0, x1 = p[:,0,0,None,None], p[:,1,0,None,None]
    t = (y-y0)/span[:,None,None].clamp_min(1)
    dist2 = torch.minimum((y-y0).square()+(x-x0).square(), (y-y1).square()+(x-x1).square())
    heat = torch.exp(-dist2/50)
    broad = torch.exp(-dist2/288)
    lat = x - (x0 + (x1-x0)*t)
    band = torch.exp(-.5*(lat/27).square()) * torch.sigmoid(torch.minimum(y-y0,y1-y)/4.)
    geom = float(mode in ('pair','geometry'))
    # Relative lateral/axial coordinates, projected pitch, and fine phase.
    phase = (2*math.pi*130)*t
    phase_gate = band * float(mode == 'pair')
    maps = torch.stack((heat, broad, band*geom, (lat/24)*band*geom,
                        (t-.5)*2*band*geom, (span[:,None,None]-245)/15*band*geom,
                        torch.cos(phase)*phase_gate, torch.sin(phase)*phase_gate),1)
    return maps * valid[:,None,None,None]


def image_features(batch, top):
    x,q,z = batch[:,:3].float().split(1,1)
    h,w = x.shape[-2:]
    logit = torch.logit(q, eps=1e-5)
    # Subtract the local background before finite differences.
    padded = F.pad(x,(1,1,1,1),mode='replicate')
    xx = 2*x - padded[:,:,1:-1,:-2] - padded[:,:,1:-1,2:]
    yy = 2*x - padded[:,:,:-2,1:-1] - padded[:,:,2:,1:-1]
    hp = x - F.avg_pool2d(x,5,1,2,count_include_pad=False)
    fine = torch.cat((xx,yy,hp),1).div(.035).clamp(-8,8)
    row = (torch.arange(h,device=x.device)[None,None,:,None]+top[:,None,None,None]-(N-1)/2)/(N/2)
    channels = torch.cat((fine,q,logit/10,(z/.05).clamp_max(5),
                          z, row.expand(-1,1,h,w)),1)
    return channels,logit,z


class ResidualUNet(nn.Module):
    def __init__(self, plan):
        super().__init__()
        arch = plan['architecture']
        self.core = get_network_from_plans(arch['network_class_name'],arch['arch_kwargs'],
                                          arch['_kw_requires_import'],8,2,deep_supervision=False)
        widths = arch['arch_kwargs']['features_per_stage']
        self.condition = nn.ModuleList([nn.Conv2d(PROMPTS,2*w,1,bias=False) for w in widths[:3]])
        for layer in self.condition:
            nn.init.normal_(layer.weight, std=.03)
        # All variants start from identical image-only probabilities and depth.
        last = self.core.decoder.seg_layers[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self,batch,points,top,mode):
        h,w = batch.shape[-2:]
        features,base,z = image_features(batch,top)
        prior = marker_features(points,h,w,mode)
        x = features
        skips = []
        for i,stage in enumerate(self.core.encoder.stages):
            x = stage(x)
            if i < len(self.condition):
                p = F.avg_pool2d(prior,2**i) if i else prior
                gain,offset = self.condition[i](p).chunk(2,1)
                x = x*(1.+gain.tanh())+offset
            skips.append(x)
        resid = self.core.decoder(skips).float()
        logits = base + resid[:,:1]
        support = F.max_pool2d(batch[:,1:2].float(),5,1,2)
        depth = (z + .01*support*resid[:,1:2]).clamp_min(0)
        return logits,depth


def losses(logits,depth,targets):
    y,d = targets.float().split(1,1)
    prob = logits.sigmoid()
    axes = (1,2,3)
    dice_loss = 1 - ((2*(prob*y).sum(axes)+1)/(prob.sum(axes)+y.sum(axes)+1)).mean()
    # Normalize by foreground size to keep boundary errors visible.
    ce = F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    ce = (ce.sum(axes)/y.sum(axes).clamp_min(1)).mean()
    error = depth-d
    fg = ((y>0)|(d>.002)).float()
    mse = (error.square()*fg).sum()/fg.sum().clamp_min(1)
    bkg = (error.square()*(1-fg)).sum()/(1-fg).sum().clamp_min(1)
    phys = (mse+3*bkg)*100.
    return torch.stack((dice_loss + .4*ce + .25*phys, dice_loss, ce, phys))
