"""Shape-bank transforms used by the frozen 400_6 scout."""
import torch
from torch.nn import functional as F

ROI_H,ROI_W,NOMINAL=320,192,224.


def canonical_axis(u):
    sign=torch.where((u[:,1]<0)|((u[:,1]==0)&(u[:,0]<0)),-1.,1.)
    return u*sign[:,None]


def geometry_from_points(points,height,width):
    valid=torch.isfinite(points).all((1,2)) & (points>=0).all((1,2)) & (points[...,0]<width).all(1) & (points[...,1]<height).all(1)
    safe=torch.where(valid[:,None,None],points,torch.zeros_like(points)).float();delta=safe[:,1]-safe[:,0];L=delta.norm(dim=1)
    # Simulation has 64–266px marker pairs. Allow broad real detector errors,
    # but invalid or geometrically implausible pairs fall back to the scout.
    valid=valid & (L>=20)&(L<=400)
    axis=canonical_axis(delta/L[:,None].clamp_min(1));axis=torch.where(valid[:,None],axis,torch.tensor([0.,1.],device=points.device))
    return safe.mean(1),axis,L,valid


def estimate_geometry(prob):
    """Image-only moment estimate from the shared scout, no oracle point inputs."""
    n,h,w=prob.shape; p=prob.float();device=p.device
    coarse=F.avg_pool2d(p[:,None],8,8);score=F.avg_pool2d(coarse,13,1,6,count_include_pad=False)[:,0]
    k=score.flatten(1).argmax(1);ch,cw=score.shape[-2:];cx=(k%cw).float()*8+3.5;cy=(k//cw).float()*8+3.5
    yy=torch.arange(h,dtype=torch.float32,device=device)[None,:,None];xx=torch.arange(w,dtype=torch.float32,device=device)[None,None,:]
    area=((xx-cx[:,None,None]).abs()<=180)&((yy-cy[:,None,None]).abs()<=180)
    weight=(p-.35).clamp_min(0)*area
    weight=torch.where((weight.sum((1,2))>1e-5)[:,None,None],weight,p.square()*area+1e-7*area)
    norm=weight.sum((1,2)).clamp_min(1e-6);mx=(weight*xx).sum((1,2))/norm;my=(weight*yy).sum((1,2))/norm
    x=xx-mx[:,None,None];y=yy-my[:,None,None];a=(weight*x.square()).sum((1,2))/norm;b=(weight*x*y).sum((1,2))/norm;d=(weight*y.square()).sum((1,2))/norm
    angle=.5*torch.atan2(2*b,a-d);u=canonical_axis(torch.stack((angle.cos(),angle.sin()),1));ev=(a+d+((a-d).square()+4*b.square()).sqrt())/2
    L=(12*ev.clamp_min(0)).sqrt().clamp(64,350)
    return torch.stack((mx,my),1),u,L


def aligned_grid(center,axis,length,det_h,det_w,roi_h=ROI_H,roi_w=ROI_W,nominal=NOMINAL,min_scale=.65):
    """Sample native coordinates into marker/scout-normalized detector coordinates."""
    d=center.device;scale=(length/nominal).clamp(min_scale,2.)
    along=(torch.arange(roi_h,device=d,dtype=torch.float32)-(roi_h-1)/2)[None,:,None]*scale[:,None,None]
    lat=(torch.arange(roi_w,device=d,dtype=torch.float32)-(roi_w-1)/2)[None,None,:]*scale[:,None,None]
    x=center[:,0,None,None]+axis[:,0,None,None]*along+axis[:,1,None,None]*lat
    y=center[:,1,None,None]+axis[:,1,None,None]*along-axis[:,0,None,None]*lat
    return torch.stack((2*x/(det_w-1)-1,2*y/(det_h-1)-1),-1),scale


def restore_logits(local,center,axis,scale,height,width):
    """Differentiable mapping of local logits back to the full original pixel grid."""
    rh,rw=local.shape[-2:];d=center.device
    x=torch.arange(width,dtype=torch.float32,device=d)[None,None,:]-center[:,0,None,None]
    y=torch.arange(height,dtype=torch.float32,device=d)[None,:,None]-center[:,1,None,None]
    a=(x*axis[:,0,None,None]+y*axis[:,1,None,None])/scale[:,None,None]
    l=(x*axis[:,1,None,None]-y*axis[:,0,None,None])/scale[:,None,None]
    grid=torch.stack((2*l/(rw-1),2*a/(rh-1)),-1)
    value=F.grid_sample(local.float(),grid,align_corners=True,padding_mode='zeros')
    valid=(grid.abs()<=1).all(-1)
    return torch.where(valid[:,None],value,torch.full_like(value,-16.))
