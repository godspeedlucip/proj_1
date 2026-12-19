"""Frozen E6/E5 segmentation and attenuation head for 400_6 inference."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from dynamic_network_architectures.architectures.unet import PlainConvUNet


def marker_geometry(points, height, width, enabled=True):
    """Order-invariant point, segment proximity, signed axial interior, validity planes.

    Invalid/missing pairs are exactly zero. The spatial features are not hard masks.
    """
    n=points.shape[0]
    if not enabled:
        return points.new_zeros((n,4,height,width)), points.new_zeros((n,height,width))
    valid=torch.isfinite(points).all((1,2)) & (points>=0).all((1,2)) & (points[...,0]<width).all(1) & (points[...,1]<height).all(1)
    points=torch.where(valid[:,None,None],points,torch.zeros_like(points)).float()
    vec=points[:,1]-points[:,0];length=vec.norm(dim=1);valid=valid & (length>=1.)
    unit=vec/length[:,None].clamp_min(1.)
    center=points.mean(1)
    yy=torch.arange(height,device=points.device,dtype=torch.float32)[None,:,None]-center[:,1,None,None]
    xx=torch.arange(width,device=points.device,dtype=torch.float32)[None,None,:]-center[:,0,None,None]
    axial=xx*unit[:,0,None,None]+yy*unit[:,1,None,None]
    lateral=xx*unit[:,1,None,None]-yy*unit[:,0,None,None]
    beyond=(axial.abs()-length[:,None,None]/2).clamp_min(0.)
    distance2=lateral.square()+beyond.square()
    scale=(length*.10).clamp(14.,36.)[:,None,None]
    point=torch.exp(-((axial.abs()-length[:,None,None]/2).square()+lateral.square())/50.)
    band=torch.exp(-distance2/(2*scale.square()))
    inside=torch.tanh((length[:,None,None]/2-axial.abs())/20.)
    valid_map=valid[:,None,None].expand(n,height,width)
    maps=torch.stack((point,band,inside,valid_map.float()),1)*valid[:,None,None,None]
    # Bound far-away responses with a soft logit penalty, not a hard output crop.
    # Width selected from SIMULATION TRAINING masks only: 99.9% of pixels
    # were within .158 x endpoint separation. Extra 8 px tolerates point error.
    radial_limit=(.18*length+8).clamp_min(24.)[:,None,None]
    axial_margin=(.05*length+10)[:,None,None]
    excess=(lateral.abs()-radial_limit).clamp_min(0)/8. + (beyond-axial_margin).clamp_min(0)/6.
    penalty=excess.clamp_max(16.)*valid_map
    return maps,penalty


def box_blur(x,k):
    return F.avg_pool2d(F.avg_pool2d(x,(1,k),stride=1,padding=(0,k//2),count_include_pad=False),(k,1),stride=1,padding=(k//2,0),count_include_pad=False)


def image_features(image):
    """Raw z-score and physically scaled fine, denoised and broad wire contrast."""
    x=image.float();dims=(-2,-1)
    z=(x-x.mean(dims,keepdim=True))/x.std(dims,keepdim=True,unbiased=False).clamp_min(1e-6)
    s3=box_blur(x,3);s5=box_blur(x,5);s9=box_blur(x,9);s17=box_blur(x,17)
    fine=((x-s5)/.035).clamp(-10,10)
    band=((s3-s9)/.040).clamp(-10,10)
    wide=((s5-s17)/.060).clamp(-10,10)
    return torch.cat((z,fine,band,wide),1)


class CalibratedMarkerUNet(nn.Module):
    """Native PlainConvUNet encoder/decoder; marker features also enter every scale."""
    def __init__(self,widths,deep_supervision=False):
        super().__init__(); self.widths=tuple(widths);n=len(widths)
        self.core=PlainConvUNet(input_channels=8,n_stages=n,features_per_stage=list(widths),conv_op=nn.Conv2d,kernel_sizes=[[3,3]]*n,strides=[[1,1]]+[[2,2]]*(n-1),n_conv_per_stage=[2]*n,num_classes=4,n_conv_per_stage_decoder=[2]*(n-1),conv_bias=True,norm_op=nn.InstanceNorm2d,norm_op_kwargs={'eps':1e-5,'affine':True},nonlin=nn.LeakyReLU,nonlin_kwargs={'inplace':True},deep_supervision=deep_supervision)
        self.adapters=nn.ModuleList(nn.Conv2d(4,w,1,bias=False) for w in widths)
        self.core.apply(PlainConvUNet.initialize)
        for adapter in self.adapters: nn.init.normal_(adapter.weight,std=.05)

    @property
    def decoder(self):return self.core.decoder

    def forward(self, features, points, enabled=True,return_aux=False):
        h,w=features.shape[-2:];prior,penalty=marker_geometry(points,h,w,enabled)
        x=torch.cat((features,prior.to(features.dtype)),1);skips=[]
        for stage,adapter in zip(self.core.encoder.stages,self.adapters):
            x=stage(x)
            p=F.adaptive_avg_pool2d(prior,x.shape[-2:]); x=x+adapter(p).to(x.dtype)
            skips.append(x)
        logits=self.core.decoder(skips)
        envelope=logits[:,3:4].float();attenuation=F.softplus(logits[:,2:3].float())
        envelope_penalty=.5*F.logsigmoid(envelope[:,0])
        seg=torch.stack((logits[:,0].float(),logits[:,1].float()-penalty+envelope_penalty),1)
        return (seg,attenuation,envelope) if return_aux else seg


def build_network(widths=(16,32,64,128,256,320),deep_supervision=False):
    return CalibratedMarkerUNet(widths,deep_supervision)


class MaskToDepthHead(nn.Module):
    """Input: image features(4), mask, expanded support, latent, envelope, endpoint."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(9,16,3,padding=1),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(16,16,3,padding=1),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(16,8,3,padding=1),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(8,1,1))
        with torch.no_grad():
            self.net[-1].bias.fill_(-2.7)

    def forward(self,features):
        if features.ndim!=4 or features.shape[1]!=9:raise ValueError('Expected 9 aligned feature maps')
        support=features[:,5:6].float().clamp(0,1)
        # softplus directly produces original attenuation units, without exp/log inverse.
        amplitude=F.softplus(self.net(features).float())
        return amplitude*support
