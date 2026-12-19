"""Training-only, paired draws. No validation callback or best-epoch selection."""
from copy import deepcopy
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from . import cohort as c
from .cli import EPOCHS, ARMS
from .network import ResidualUNet, losses
from .stage1 import CACHE


def draw(seed, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([seed,epoch]))
    return rng.choice(8580,858,replace=False),rng.integers(0,4,size=66)


def run_path(arm,seed):
    return c.ROOT/'runs'/str(seed)/arm


def checkpoint(folder,epoch=EPOCHS):
    return folder/f'checkpoint_{epoch:04d}.pt'


def state_hash(net):
    h = hashlib.sha256()
    for a in net.state_dict().values():
        h.update(a.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def cache_info():
    status = c.read(CACHE/'complete.json')
    plan = c.read(CACHE/'plan.json')
    assert status['plan'] == c.digest(CACHE/'plan.json') and status['n']==8580
    assert c.digest(CACHE/'origins.npy') == status['origins']
    assert (CACHE/'train.npy').stat().st_size == status['bytes']
    assert plan['manifest'] == c.digest(c.MANIFEST)
    return plan


def load_data(device,arm,smoke):
    rows = c.rows('train')
    origin = np.load(CACHE/'origins.npy')
    images = np.load(CACHE/'train.npy',mmap_mode='c')
    assert images.shape == (8580,5,*c.CROP)
    if arm == 'off':
        points = np.zeros((len(rows),2,2),np.float32)
    else:
        points = np.array([r['points'] for r in rows],np.float32)-origin[:,None].astype(np.float32)
    count = 26 if smoke else len(rows)
    return (torch.from_numpy(images[:count]).to(device),torch.tensor(points[:count],device=device),
            torch.tensor(origin[:count,1],device=device))


def augment(batch,points,top,flip):
    h,w = c.CROP
    if flip & 1:
        batch = batch.flip(-1)
        points = points.clone()
        points[:,:,0] = w-1-points[:,:,0]
    if flip & 2:
        batch = batch.flip(-2)
        points = points.clone()
        points[:,:,1] = h-1-points[:,:,1]
        top = c.N-h-top
    return batch,points,top


def run(device,args):
    smoke = args.cmd=='smoke'
    arm,seed = args.arm,getattr(args,'seed',4101)
    plan = cache_info()
    out = c.ROOT/'smoke'/arm if smoke else run_path(arm,seed)
    out.mkdir(parents=True,exist_ok=True)
    if not smoke:
        for k in ARMS:
            check = c.read(c.ROOT/'smoke'/k/'reload.json')
            assert check['reloaded'] and check['updates']==2 and check['plan']==c.digest(CACHE/'plan.json')
            assert check['model_code'] == c.digest(c.HERE/'network.py')
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = ResidualUNet(plan).to(device,memory_format=torch.channels_last)
    ema = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.00003,fused=True)
    cfg = dict(arm=arm,seed=seed,epochs=EPOCHS,train_views=8580,views_per_epoch=858,batch=13,
               schedule='linear warmup 132 steps then cosine',peak_lr=.001,save_every=10,
               validated=False,ema=.98,init=state_hash(net),plan=c.digest(CACHE/'plan.json'),
               model_code=c.digest(c.HERE/'network.py'),trainer_code=c.digest(c.HERE/'train.py'))
    start = 1
    existing = sorted(out.glob('checkpoint_*.pt'))
    if getattr(args,'resume',False):
        if not existing:
            raise FileNotFoundError('Resume requires a numbered checkpoint')
        state = torch.load(existing[-1],map_location='cpu',weights_only=True)
        assert state['config'] == cfg
        net.load_state_dict(state['weights'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer'])
        start = state['epoch']+1
    elif not smoke and (existing or (out/'config.json').exists()):
        raise FileExistsError(out)
    c.write(out/'config.json',cfg)
    print('Start',out,cfg,flush=True)
    start_time = time.monotonic()
    x,p,t = load_data(device,arm,smoke)
    print('Training data loaded',tuple(x.shape),round(time.monotonic()-start_time,1),'s',flush=True)
    net.train()
    for epoch in range(start,2 if smoke else EPOCHS+1):
        started = time.monotonic()
        indices,flips = draw(seed,epoch)
        if smoke:
            indices = np.arange(26)
        steps = len(indices)//13
        totals = torch.zeros(4,device=device)
        ix = torch.tensor(indices,device=device).reshape(steps,13)
        for j in range(steps):
            step = (epoch-1)*66+j+1
            if step <= 132:
                lr = .001*step/132
            else:
                lr = 1e-5 + .00099*.5*(1+math.cos(math.pi*(step-132)/(EPOCHS*66-132)))
            opt.param_groups[0]['lr'] = lr
            ii = ix[j]
            batch,pts,top = augment(x.index_select(0,ii),p[ii],t[ii],flips[j])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,z = net(batch[:,:3],pts,top,arm)
            terms = losses(logits,z,batch[:,3:])
            terms[0].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,foreach=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.02,1/step))
                totals += terms.detach()
        stats = (totals/steps).tolist()
        if not np.isfinite(stats).all():
            raise FloatingPointError((epoch,stats))
        metrics = dict(epoch=epoch,seconds=round(time.monotonic()-started,3),lr=lr,updates=steps,
                       training_views=len(indices),unique=len(set(indices)),draw_sha256=hashlib.sha256(
                           indices.tobytes()+flips.tobytes()).hexdigest(),loss=stats[0],
                       train_soft_dice=1.-stats[1],ce=stats[2],physical_loss=stats[3])
        c.write(out/'epochs'/f'{epoch:04d}.json',metrics)
        print(json.dumps(metrics),flush=True)
        if smoke or epoch%10 == 0:
            path = checkpoint(out,epoch)
            save(path,dict(epoch=epoch,config=cfg,weights=net.state_dict(),
                           ema=ema.state_dict(),optimizer=opt.state_dict()))
            print('Saved',path,flush=True)
    if smoke:
        saved = torch.load(path,map_location='cpu',weights_only=True)
        other = ResidualUNet(plan).to(device,memory_format=torch.channels_last).eval()
        other.load_state_dict(saved['ema'])
        with torch.inference_mode():
            inputs = (x[:1,:3],p[:1],t[:1],arm)
            a = ema(*inputs)
            b = other(*inputs)
            for before,after in zip(a,b):
                assert after.shape==(1,1,*c.CROP) and torch.isfinite(after).all()
                torch.testing.assert_close(before,after)
            assert not torch.equal(b[0],torch.logit(x[:1,1:2],eps=1e-5))
        c.write(out/'reload.json',dict(reloaded=True,updates=steps,plan=cfg['plan'],model_code=cfg['model_code']))
    print('Completed',arm,seed,'seconds',time.monotonic()-start_time,flush=True)
