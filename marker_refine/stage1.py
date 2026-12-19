"""Frozen, verified 400_6 E6 image-only scout and E5 historical reference."""
import os
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from . import alignment, scout
from . import cohort as c

BANK = c.STORE / 'phase2_400_6_shape_fusion_fade_v1'
CACHE = c.ROOT / 'preprocessed'
PLAN = c.STORE / 'phase2_400_6/preprocessed/Dataset510_Phase14006OracleMarkers/CalibratedMaskPlans.json'


class Frozen:
    """Replicate the legacy soft shape-bank blend and attenuation head without training."""
    def __init__(self, arm, device):
        audit = c.read(c.ROOT/'audit.json')
        if 'frozen_sources' in audit:
            for name in ('scout.py','alignment.py','detector.py'):
                assert c.digest(c.HERE/name) == audit['frozen_sources'][name]
        else:
            # Original receipts identify the two archived files before extracting inference code.
            assert audit['legacy_network'] == '2bc4e80d1fc62b75567653006e880180c00acdbcc05c9d49b174898a8789f102'
            assert audit['legacy_head'] == '0ddc08182e69b9d51825d43b656bcc443e24359dd7517b828305abc775824507'
        assert c.digest(c.weight(arm)) == c.SHAS[arm]
        state = torch.load(c.weight(arm), map_location='cpu', weights_only=True)
        src = state['config']['source']
        assert src['manifest_sha256'] == audit['original_manifest'] and src['arm'] == arm
        assert c.digest(BANK/'shape_bank.npz') == src['shape_bank_sha256']
        assert c.digest(BANK/'sim_selection.json') == src['selection_sha256']
        self.model = scout.build_network()
        self.head = scout.MaskToDepthHead()
        self.model.load_state_dict(state['base_state'])
        self.head.load_state_dict(state['head'])
        for m in (self.model, self.head):
            m.to(device).eval().requires_grad_(False)
        self.guided = arm == 'on'
        bank = np.load(BANK/'shape_bank.npz')
        self.mean, self.centers = [torch.as_tensor(bank[k], device=device) for k in ('mean','centers')]
        self.choice = c.read(BANK/'sim_selection.json')[arm]['choice']
        assert self.choice['prior'] == 'matched'

    def blend(self, x, prob, p):
        # Identical to the archived "matched" inference path. Clean views with
        # a zero noise gate bypass shape retrieval exactly.
        r = (x - scout.box_blur(x,3))[:,:,::4,::4].flatten(1)
        mad = 1.4826*(r - r.median(1).values[:,None]).abs().median(1).values
        alpha = ((mad-.0015)/.006).clamp(0,1) * self.choice['weight']
        if not alpha.any():
            return prob
        h,w = prob.shape[-2:]
        if self.guided:
            center,u,length,_ = alignment.geometry_from_points(p,h,w)
        else:
            center,u,length = alignment.estimate_geometry(prob)
        grid,scale = alignment.aligned_grid(center,u,length,h,w)
        reduced = F.avg_pool2d(F.grid_sample(prob[:,None],grid,align_corners=True),4).flatten(1)
        scores = 2*(reduced @ self.centers.T)/(reduced.sum(1)[:,None]+self.centers.sum(1)[None]).clamp_min(1e-6)
        vals,indices = scores.topk(4,dim=1)
        matched = (self.centers[indices]*(vals/.035).softmax(1)[:,:,None]).sum(1)
        matched = torch.where(vals[:,:1]>.1,matched,self.mean[None])
        patch = F.interpolate(matched.reshape(-1,1,80,48),size=(320,192),mode='bilinear',align_corners=True)
        prior = alignment.restore_logits(patch,center,u,scale,h,w)[:,0].clamp(0,1)
        return prob*(1-alpha[:,None,None]) + prior*alpha[:,None,None]

    @torch.inference_mode()
    def __call__(self, x, points=None):
        if not self.guided:
            points = x.new_zeros((len(x),2,2))
        features = scout.image_features(x)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            seg,a,env = self.model(features,points,self.guided,return_aux=True)
        q = self.blend(x,seg.float().softmax(1)[:,1],points)[:,None]
        support = F.max_pool2d(q,5,1,2)
        end = scout.marker_geometry(points,*x.shape[-2:],self.guided)[0][:,:1]
        inputs = torch.cat((features,q,support,.25*a,env.sigmoid(),end),1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            depth = self.head(inputs)
        return q,depth


def origin(q):
    """Integer native window centered on the image-only soft foreground."""
    h,w = c.CROP
    wt = (q[:,0]-.35).clamp_min(0)
    total = wt.sum((1,2))
    means = []
    for axis, size in [(1,w),(2,h)]:
        coord = torch.arange(c.N,device=q.device,dtype=q.dtype)
        mu = (wt.sum(axis)*coord).sum(1)/total.clamp_min(1e-6)
        mu = torch.where(total > 1e-6,mu,(c.N-1)*.5)
        means.append((mu-(size-1)*.5).round().long().clamp(0,c.N-size))
    return torch.stack(means,1)


def window(xy):
    h,w = c.CROP
    b = torch.arange(len(xy), device=xy.device)[:,None,None]
    y = xy[:,1,None,None] + torch.arange(h,device=xy.device)[None,:,None]
    x = xy[:,0,None,None] + torch.arange(w,device=xy.device)[None,None,:]
    return b, y, x


def crop(img, xy):
    return img[:,0][window(xy)][:,None]


def replace(img, patch, xy):
    out = img.clone()
    out[:,0][window(xy)] = patch[:,0]
    return out


class Views(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return tuple(a[None] for a in c.load_view(self.rows[index]))


def loader(rows):
    return DataLoader(Views(rows),batch_size=6,num_workers=6,pin_memory=True,prefetch_factor=2)


def plan():
    arch = c.read(PLAN)['configurations']['2d']['architecture']
    kw = arch['arch_kwargs']
    kw.update(n_stages=5,features_per_stage=[24,48,96,160,192],
              n_conv_per_stage=[2]*5, n_conv_per_stage_decoder=[2]*4,
              kernel_sizes=[[3,3]]*5,strides=[[1,1]]+[[2,2]]*4)
    if arch != c.plan()['architecture']:
        raise ValueError('Dataset510 2D plan differs from the 400_6 refiner')
    return dict(source_plan_sha=c.digest(PLAN),architecture=arch,patch_size=c.CROP,
                scout_sha=c.SHAS['off'],manifest=c.digest(c.MANIFEST),
                training_views=8580,epoch_views=858,batch_size=13,
                cache_channels=['image','E6_probability','E6_attenuation','target_mask','target_attenuation'])


@torch.inference_mode()
def prepare(device):
    start = time.monotonic()
    rows = c.rows('train')
    assert len(rows) == 8580 and len({r['case'] for r in rows}) == 286
    assert all(r['split']=='train' for r in rows)
    CACHE.mkdir(parents=True,exist_ok=True)
    if (CACHE/'complete.json').exists():
        raise RuntimeError('Existing prepared data')
    config = plan()
    c.write(CACHE/'plan.json',config)
    model = Frozen('off',device)
    arr = np.lib.format.open_memmap(CACHE/'train.npy',mode='w+',dtype=np.float32,shape=(len(rows),5,*c.CROP))
    positions = []
    n = outside = 0
    for batch in loader(rows):
        x,y,d = [t.to(device,non_blocking=True) for t in batch]
        q,z = model(x)
        xy = origin(q)
        data = torch.cat([crop(t,xy) for t in (x,q,z,y,d)],1)
        if not torch.isfinite(data).all():
            raise ValueError(n)
        outside += int((y.sum((1,2,3)) != data[:,3].sum((1,2))).sum())
        positions.extend(xy.cpu().tolist())
        arr[n:n+len(x)] = data.cpu().numpy()
        n += len(x)
        if n%300 == 0 or n==len(rows):
            print('training cache',n,'elapsed',round(time.monotonic()-start,1),'views with FG outside',outside,flush=True)
    arr.flush()
    assert len(positions) == n == len(rows)
    np.save(CACHE/'origins.npy',np.asarray(positions))
    c.write(CACHE/'complete.json',dict(n=n,outside=outside,plan=c.digest(CACHE/'plan.json'),
                                      origins=c.digest(CACHE/'origins.npy'),bytes=os.stat(CACHE/'train.npy').st_size))
