import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
import yaml

from .clicks import encode_clicks, sample_initial_clicks, sample_training_click
from .data import load_manifest, make_records, prepare_sample
from .geometry import build_targets, decode_landmarks
from .losses import compute_losses
from .model import HRNet18s, feedback


def learning_rate(step,steps_epoch,cfg):
    milestones=[cfg["steps"]-e*steps_epoch for e in cfg.get("decay_epochs_before_end",[20,10])]
    return cfg["lr"] * .1**sum(0 < m <= step for m in milestones)


def dataset(cfg):
    if cfg.get("manifest"):
        return load_manifest(cfg["manifest"])
    if cfg.get("source")!="synthetic":
        raise ValueError("set manifest to a local labeled dataset; use smoke configs for synthetic runs")
    return make_records(cfg["domain"],cfg["seed"],cfg.get("groups",8))


def train_batch(samples,config,optimizer,*,model,rng,device,gradient_audit=None):
    states=[sample_initial_clicks(s,rng,config) for s in samples]
    targets=[build_targets(s.mask,s.polyline,t,model.count) for s,(_,t) in zip(samples,states)]
    tensor=lambda arrays:torch.from_numpy(np.stack(arrays)).to(device)
    x=tensor([s.image for s in samples])
    t={k:tensor([v[k] for v in targets]) for k in ("index","distance","mask")}
    current=list(range(len(samples)))
    previous=None
    logged=[]
    optimizer.zero_grad(set_to_none=True)
    totals=[]
    for step in range(config.get("tmax",3)+1):
        enc=tensor([encode_clicks(states[i][0],samples[i].mask.shape,config.get("click_radius",3)) for i in current])
        outputs=model(x[current],enc,previous)
        losses=compute_losses(outputs,{k:v[current] for k,v in t.items()},config)
        totals.append(losses["total"])
        logged.append(dict(round=step, samples=current, clicks=[[list(c) for c in states[i][0]] for i in current],
                           history=previous is not None,**{k:float(v.detach()) for k,v in losses.items()}))
        if step==config.get("tmax",3):
            break
        with torch.no_grad():
            coords=decode_landmarks(outputs[0]).cpu().numpy()
            ds=outputs[1].cpu().numpy()
            following=[]
            for j,i in enumerate(current):
                click=sample_training_click(dict(points=coords[j],distance=ds[j]),targets[i],config)
                if click is not None:
                    states[i][0].append(click)
                    following.append(j)
            if not following:
                break
            previous=feedback(outputs)[following]
            current=[current[j] for j in following]
    torch.stack(totals).mean().backward()
    if gradient_audit is not None:
        for name,head in enumerate(model.heads):
            gradient_audit[str(name)]=sum(float(p.grad.norm()) for p in head.parameters() if p.grad is not None)
    optimizer.step()
    return logged


def make_model(cfg):
    return HRNet18s(cfg.get("width",18),cfg.get("blocks",2),cfg.get("landmarks",33))


def config_read(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def json_write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),
                          encoding="utf-8")


def save_model(path,state):
    temporary=path.with_suffix(".tmp")
    torch.save(state,temporary)
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--resume")
    a=p.parse_args()
    cfg=config_read(a.config)
    torch.set_num_threads(cfg.get("threads",4))
    device=torch.device(cfg.get("device","cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg["seed"])
    rng=np.random.default_rng(cfg["seed"])
    records=dataset(cfg)
    ids=[{k:r.get(k) for k in ("group_id","image_id","object_id","split","label_source","seed")} for r in records]
    split_digest=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()
    manifest_sha=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest() if cfg.get("manifest") else None
    train=[r for r in records if r["split"]=="train"]
    batch=cfg["batch"]
    if not train or batch<1:
        raise ValueError("nonempty training split and positive batch required")
    epoch=math.ceil(len(train)/batch)
    cache=[prepare_sample(r,cfg["shape"]) for r in train] if cfg.get("source")=="synthetic" else None
    model=make_model(cfg).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"])
    out=Path(cfg["output"]); out.mkdir(parents=True,exist_ok=True)
    start=0
    if a.resume:
        ck=torch.load(a.resume,map_location=device)
        if ck["config"]!=cfg or ck["split_sha256"]!=split_digest or ck["manifest_sha256"]!=manifest_sha:
            raise ValueError("configuration or dataset changed since checkpoint")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start=ck["step"]
    json_write(out/"run.json",dict(config=cfg,device=str(device),python=platform.python_version(),torch=torch.__version__,
                                 split_sha256=split_digest,manifest_sha256=manifest_sha,steps_per_epoch=epoch,samples=ids,
                                 params=sum(p.numel() for p in model.parameters())))
    if start == 0:
        s=cache[0] if cache else prepare_sample(train[0],cfg["shape"])
        np.savez_compressed(out/"sample.npz",image=s.image,other=s.other,**build_targets(s.mask,s.polyline,s.tips,model.count))
    with (out/"training.jsonl").open("a" if a.resume else "w",encoding="utf-8") as log:
        for step in range(start,cfg["steps"]):
            rng=np.random.default_rng(np.random.SeedSequence([cfg["seed"],step//epoch]))
            order=rng.permutation(len(train))
            start_i=(step%epoch)*batch
            subset=order[start_i:start_i+batch]
            samples=[cache[i] if cache else prepare_sample(train[i],cfg["shape"]) for i in subset]
            lr=learning_rate(step,epoch,cfg)
            for group in opt.param_groups:
                group["lr"]=lr
            audit={} if step==start else None
            rr=train_batch(samples,cfg,opt,model=model,rng=np.random.default_rng(np.random.SeedSequence([cfg["seed"],step,1])),
                           device=device,gradient_audit=audit)
            log.write(json.dumps(dict(step=step+1,lr=lr,objects=[[s.record[k] for k in ("image_id","object_id")] for s in samples],
                                      rounds=rr,gradient_norms=audit),default=lambda v:v.item())+"\n")
            log.flush()
            if (step+1)%cfg.get("save_every",500)==0 or step+1==cfg["steps"]:
                save_model(out/"model.pt",dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,
                           config=cfg,split_sha256=split_digest,manifest_sha256=manifest_sha))
    print(f"{cfg['domain']}: {cfg['steps']} optimizer steps, {out / 'model.pt'}")


if __name__=="__main__":
    main()
