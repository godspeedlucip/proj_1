"""One final test pass, no threshold or epoch search. Also supports single-image use."""
import csv
import time
from pathlib import Path
import numpy as np
import tifffile
import torch

from . import cohort as c
from .cli import ARMS,SEEDS,EPOCHS
from .metrics import NAMES,away,view_stats,to_mm
from .network import ResidualUNet
from .stage1 import Views,Frozen,origin,crop,replace,module,CACHE
from .train import checkpoint,run_path,cache_info

OUT = c.PROJECT/'test_results/phase2_paired_4006_v1'
MM = c.PROJECT/'training_data/training/nnunet/phase2/Dataset505_Phase14002PredictedMarkers'
DETECTOR = MM/'phase1_marker_epoch004.pt'
EXTRA = ('pair_disabled','pair_jitter2','pair_phase1')
LEGACY = ('legacy_off','legacy_on')


def csv_write(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.part')
    with tmp.open('w') as handle:
        w = csv.DictWriter(handle,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def network(device,arm,seed):
    state = torch.load(checkpoint(run_path(arm,seed)),weights_only=True,map_location='cpu')
    cfg = state['config']
    assert cfg['arm']==arm and cfg['seed']==seed and state['epoch']==EPOCHS
    assert cfg['model_code']==c.digest(c.HERE/'network.py') and cfg['plan']==c.digest(CACHE/'plan.json')
    m = ResidualUNet(c.read(CACHE/'plan.json'))
    m.load_state_dict(state['ema'])
    return m.to(device,memory_format=torch.channels_last).eval()


def detector(device):
    assert c.digest(DETECTOR)=='41953c21438e8b93e938c33d55a4bcf7b780271ae4bbcd6170a6f5daaa5ab768'
    state = torch.load(DETECTOR,map_location='cpu',weights_only=True)
    assert state['epoch']==4
    assert not set(state['fit_groups']).intersection(r['case'] for r in c.rows('test'))
    cls = module(c.PROJECT/'model_networks/phase1/marker_pipeline/models/unet2d.py').MarkerUNet2D
    model = cls(widths=state['config']['widths'])
    model.load_state_dict(state['state_dict'])
    return model.to(device).eval()


def phase1_points(model,x):
    from torch.nn import functional as F
    lo,hi = x.amin((2,3),keepdim=True),x.amax((2,3),keepdim=True)
    heat = model((x-lo)/(hi-lo).clamp_min(1e-8)).sigmoid()[:,0]
    # Phase 1 top two local maxima with the original radius-three NMS.
    maxima = (F.max_pool2d(heat[:,None],7,1,3)[:,0]==heat) & (heat>0)
    sparse = torch.where(maxima,heat,0.)
    k = sparse.flatten(1).argmax(1)
    y = torch.arange(c.N,device=x.device)[None,:,None]-(k//c.N)[:,None,None]
    xx = torch.arange(c.N,device=x.device)[None,None,:]-(k%c.N)[:,None,None]
    v,j = torch.where(y.square()+xx.square()<=9,0.,sparse).flatten(1).max(1)
    idx = torch.stack((k,j),1)
    pt = torch.stack((idx%c.N,idx//c.N),2).float()
    span = (pt[:,0]-pt[:,1]).norm(dim=-1)
    return torch.where(((v>0)&(span>=20)&(span<=400))[:,None,None],pt,-1.)


class TestViews(Views):
    def __getitem__(self,index):
        x,y,d = super().__getitem__(index)
        r = self.rows[index]
        mm = tifffile.imread(MM/'depth'/r['case']/Path(r['mask']).name,maxworkers=1)
        if (mm.dtype!=np.float32 or not np.isfinite(mm).all() or mm.min()<0
                or not np.array_equal(mm>0,y[0]>0)):
            raise ValueError('Geometric depth support differs '+r['mask'])
        pix = np.array(c.metadata(r)['marker_pixels_rc'])
        marker = np.zeros_like(y,dtype=bool)
        marker[0,pix[:,0],pix[:,1]] = True
        return x,y.astype(bool),d,mm[None],marker


def local_inputs(x,q,z):
    xy = origin(q)
    return xy,torch.cat([crop(a,xy) for a in (x,q,z)],1)


def refine(net,mode,inputs,xy,p,q,z):
    logits,depth = net(inputs,p-xy[:,None,:],xy[:,1],mode)
    return replace(q,logits.sigmoid(),xy),replace(z,depth,xy)


def check_training():
    cache_info()
    for seed in SEEDS:
        hashes,init = set(),set()
        for arm in ARMS:
            folder = run_path(arm,seed)
            cfg = c.read(folder/'config.json')
            init.add(cfg['init'])
            assert cfg['validated'] is False
            assert sorted(folder.glob('checkpoint_*.pt'))==[checkpoint(folder,e) for e in range(10,EPOCHS+1,10)]
            seq = []
            for e in range(1,EPOCHS+1):
                m = c.read(folder/'epochs'/f'{e:04d}.json')
                assert m['epoch']==e and m['updates']==66 and m['unique']==m['training_views']==858
                seq.append(m['draw_sha256'])
            assert len(set(seq))==EPOCHS
            hashes.add(tuple(seq))
        assert len(init)==len(hashes)==1


@torch.inference_mode()
def evaluate(device):
    check_training()
    OUT.mkdir(exist_ok=True,parents=True)
    data = c.rows('test')
    assert len(data)==2430 and len({r['case'] for r in data})==81
    evidence = c.read(c.ROOT/'mm_reference.json')
    assert c.digest(MM/'manifest.json') == evidence['source_manifest']
    assert {r['case'] for r in evidence['checked']} == {r['case'] for r in data}
    batches = torch.utils.data.DataLoader(TestViews(data),batch_size=6,pin_memory=True,num_workers=6)
    scout,old = Frozen('off',device),Frozen('on',device)
    detect = detector(device)
    models = {(a,s):network(device,a,s) for a in ARMS for s in SEEDS}
    rows = []
    rng = torch.Generator(device=device).manual_seed(20261214)
    n = 0
    start = time.monotonic()
    marker_records = []
    for batch in batches:
        x,y,d,mm,mk = [a.to(device,non_blocking=True) for a in batch]
        labels = data[n:n+len(x)]
        p = torch.tensor([r['points'] for r in labels],device=device,dtype=torch.float32)
        estimated = phase1_points(detect,x)
        err = torch.cdist(p,estimated).amin(2).mean(1)
        jitter = p + 2*torch.randn(p.shape,device=device,generator=rng)
        q,z = scout(x)
        xy,inputs = local_inputs(x,q,z)
        core = away(p,c.N,c.N)
        values = {}
        for name,model,pts in [('legacy_off',scout,None),('legacy_on',old,p)]:
            u,v = (q,z) if pts is None else model(x,pts)
            values[name,0] = view_stats(u,v,model.choice['threshold'],y,d,mm,mk,core)
        for (arm,seed),model in models.items():
            modes = [(arm,arm,p if arm!='off' else torch.zeros_like(p))]
            if arm=='pair':
                modes.extend([('pair_disabled','off',torch.zeros_like(p)),
                              ('pair_jitter2',arm,jitter),('pair_phase1',arm,estimated)])
            for name,mode,points in modes:
                u,v = refine(model,mode,inputs,xy,points,q,z)
                values[name,seed] = view_stats(u,v,.5,y,d,mm,mk,core)
                if seed==SEEDS[0] and name in ARMS and n==0:
                    # First test example fixed by manifest order.
                    ex = OUT/'first_example'
                    ex.mkdir(exist_ok=True)
                    np.savez_compressed(ex/(name+'.npz'),prob=u[0,0].cpu().numpy(),attenuation=v[0,0].cpu().numpy(),
                                        mm=to_mm(v[:1])[0,0].cpu().numpy())
        val = torch.stack(list(values.values())).cpu().numpy()
        if not np.isfinite(val).all():
            raise ValueError(n)
        for i,r in enumerate(labels):
            key = dict(case=r['case'],series=r['series'],angle=r['angle'])
            for j,(arm,seed) in enumerate(values):
                rows.append(dict(**key,arm=arm,seed=seed,**dict(zip(NAMES,val[j,i]))))
            marker_records.append(dict(**key,gt=p[i].tolist(),pred=estimated[i].tolist(),
                                       mean_nearest_error_px=err[i].item(),origin=xy[i].tolist()))
        n += len(x)
        if n%150==0 or n==len(data):
            print('Evaluated',n,'views, seconds',round(time.monotonic()-start,1),flush=True)
    assert len(rows)==2430*(len(LEGACY)+len(SEEDS)*(len(ARMS)+len(EXTRA)))
    csv_write(OUT/'views.csv',rows)
    c.write(OUT/'coordinates.json',marker_records)
    c.write(OUT/'evaluation.json',dict(arms=ARMS,seeds=SEEDS,diagnostics=EXTRA,views=n,epochs=EPOCHS,
            mask_threshold=.5,legacy_thresholds=[scout.choice['threshold'],old.choice['threshold']],
            attenuation_cutoff=.015,detector=c.digest(DETECTOR),manifest=c.digest(c.MANIFEST),
            final_weights={f'{a}_{s}':c.digest(checkpoint(run_path(a,s))) for a,s in models},
            views_sha256=c.digest(OUT/'views.csv'),seconds=time.monotonic()-start))


@torch.inference_mode()
def predict(device,args):
    arr = tifffile.imread(args.image,maxworkers=1)
    if arr.shape!=(c.N,c.N) or not np.isfinite(arr).all():
        raise ValueError('Expected a single native 1056 x 1056 400_6 view')
    # Keep the same batch shape as the test pass. PyTorch's BF16 kernels can
    # otherwise round boundary logits differently for a single view.
    x = torch.as_tensor(arr,device=device,dtype=torch.float32)[None,None].repeat(6,1,1,1)
    if args.arm=='off':
        p = x.new_zeros((len(x),2,2))
    elif args.xy:
        p = x.new_tensor(args.xy).reshape(1,2,2).repeat(len(x),1,1)
    else:
        p = phase1_points(detector(device),x)
    q,z = Frozen('off',device)(x)
    xy,inputs = local_inputs(x,q,z)
    u,v = refine(network(device,args.arm,args.seed),args.arm,inputs,xy,p,q,z)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,a in [('probability',u),('mask',(u>=.5).byte()),('attenuation',v),('depth_mm',to_mm(v))]:
        tifffile.imwrite(args.out/(name+'.tif'),a[0,0].cpu().numpy(),compression='zlib')
    c.write(args.out/'prediction.json',dict(image=str(args.image),arm=args.arm,seed=args.seed,
            points=p[0].tolist() if args.arm!='off' else None,origin=xy[0].tolist(),
            model=c.digest(checkpoint(run_path(args.arm,args.seed))),scout=c.SHAS['off']))
