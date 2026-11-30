import torch
import torch.nn.functional as F
from .decode import expectation


def mean_valid(values,valid):
    valid=valid.expand_as(values)
    return torch.where(valid,values,0.).sum()/valid.sum().clamp_min(1)


def compute_ss_losses(pixel_outputs,boundary_outputs,targets,cfg):
    if len(pixel_outputs) not in (0,4) or len(boundary_outputs)!=4:
        raise ValueError("enabled decoders need four levels")
    rows=targets["valid"][:,None,:]
    pixel=targets["pixel"]; g=targets["boundary"]
    valid=rows[...,None]
    ce,dice,focal,l1=[],[],[],[]
    mode=cfg.get("focal_mode","soft_both")
    for x in pixel_outputs:
        p=x.sigmoid()*valid
        target=pixel*valid
        ce.append(mean_valid(F.binary_cross_entropy_with_logits(x,pixel,reduction="none"),valid))
        dice.append((1-(2*(p*target).sum((1,2,3))+1e-5)/(p.sum((1,2,3))+target.sum((1,2,3))+1e-5)).mean())
    for y in boundary_outputs:
        q=y.sigmoid()
        pos=-g*(1-q).square()*F.logsigmoid(y)
        neg=-(1-g).pow(4)*q.square()*F.logsigmoid(-y)
        if mode=="soft_both":
            v=pos+(1-g)*neg
        elif mode=="support_branch":
            v=torch.where(g>0,pos,neg)
        else:
            raise ValueError("unknown focal_mode")
        focal.append(mean_valid(v,valid))
        l1.append(mean_valid(F.smooth_l1_loss(expectation(y),targets["coords"],reduction="none"),rows))
    out={k:torch.stack(v).mean() if v else boundary_outputs[0].new_zeros(())
         for k,v in dict(ce=ce,dice=dice,focal=focal,smooth_l1=l1).items()}
    out["total"]=cfg.get("pixel_weight",1.)*(.9*out["ce"]+.1*out["dice"])+2*out["focal"]+out["smooth_l1"]
    return out


def ss_lr(step,steps,cfg):
    end=cfg.get("min_lr",1e-6); start=cfg.get("lr",1e-4)
    return end+(start-end)*(1-min(1,step/max(1,steps-1)))**cfg.get("poly_power",.9)
