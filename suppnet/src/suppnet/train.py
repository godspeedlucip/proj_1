import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import torch
import yaml

from .data import dataset, prepared_ll, prepared_ss
from .landmarks import StackedHourglass, ll_loss, ll_lr
from .losses import compute_ss_losses, ss_lr
from .model import SuPPNet


def config_read(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda o:o.tolist()),
                          encoding="utf-8")


def create_model(stage,cfg):
    return (StackedHourglass(cfg.get("ll_width",32)) if stage=="ll" else
            SuPPNet(cfg.get("ss_width",64),cfg.get("fusion","parallel")))


def source_id(r):
    return [r[k] for k in ("case_id","sequence_id","vessel_id","frame_id")]


def train_data(stage,cfg,rng,records):
    samples=[]; audit=[]
    for r in records:
        if r["stage"]!=stage or r["split"]!="train":
            continue
        rid=source_id(r)
        if stage=="ll":
            image,hm,weights,_=prepared_ll(r,cfg)
            samples.append((image,hm,weights)); audit.append(dict(source=rid))
            continue
        for aug in [False,True] if cfg.get("augment",True) else [False]:
            try:
                _,windows,ps,_,_,moves=prepared_ss(r,cfg,rng if aug else None)
                samples.extend(ps)
                audit.extend(dict(source=rid,moves=None if moves is None else moves.tolist(),
                                  start=w.start,stop=w.stop,rule=w.rule) for w in windows)
            except ValueError as e:
                audit.append(dict(source=rid,augment=aug,error=str(e)))
    if not samples:
        raise ValueError(f"no valid {stage} training inputs: {audit[:3]}")
    return samples,audit


def load_model(checkpoint,stage):
    ck=torch.load(checkpoint,map_location="cpu")
    if ck["stage"]!=stage:
        raise ValueError(f"expected {stage} checkpoint")
    model=create_model(stage,ck["config"])
    model.load_state_dict(ck["model"])
    torch.set_num_threads(ck["config"].get("threads",4))
    return model.eval(),ck["config"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",required=True,choices=["ll","ss"])
    p.add_argument("--config",required=True)
    a=p.parse_args()
    cfg=config_read(a.config)
    cfg.update(cfg.get(a.stage,{}))
    torch.set_num_threads(cfg.get("threads",3))
    torch.manual_seed(cfg["seed"])
    rng=np.random.default_rng(cfg["seed"])
    device=torch.device(cfg.get("device","cuda" if torch.cuda.is_available() else "cpu"))
    model=create_model(a.stage,cfg).to(device)
    params=sum(p.numel() for p in model.parameters())
    opt=(torch.optim.Adam(model.parameters(),lr=cfg["lr"]) if a.stage=="ll" else
         torch.optim.SGD(model.parameters(),lr=cfg["lr"],momentum=cfg.get("momentum",0.)))
    records=dataset(cfg)
    ids=[dict(source=source_id(r),stage=r["stage"],split=r["split"],label_source=r["label_source"]) for r in records]
    data_sha=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest() if cfg.get("manifest") else None
    split_sha=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()
    out=Path(cfg["output"])/a.stage; out.mkdir(parents=True,exist_ok=True)
    samples,audit=train_data(a.stage,cfg,rng,records)
    write_json(out/"run.json",dict(config=cfg,device=str(device),python=platform.python_version(),torch=torch.__version__,
                                   params=params,data_sha256=data_sha,split_sha256=split_sha,ids=ids,
                                   training_count=len(samples),augment_log=audit))
    if a.stage=="ll":
        np.savez_compressed(out/"sample.npz",image=samples[0][0],heatmaps=samples[0][1],weights=samples[0][2])
    else:
        np.savez_compressed(out/"sample.npz",image=samples[0][0],**samples[0][1])
    tensor=lambda batch:torch.from_numpy(np.stack(batch)).to(device)
    batch=cfg["batch"]
    maxsteps=cfg["epochs"]*math.ceil(len(samples)/batch)
    steps=0
    with (out/"training.jsonl").open("w",encoding="utf-8") as f:
        for e in range(cfg["epochs"]):
            order=rng.permutation(len(samples))
            for i in range(0,len(samples),batch):
                subset=[samples[j] for j in order[i:i+batch]]
                x=tensor([s[0] for s in subset])
                lr=ll_lr(e,cfg["lr"]) if a.stage=="ll" else ss_lr(steps,maxsteps,cfg)
                for group in opt.param_groups:
                    group["lr"]=lr
                opt.zero_grad(set_to_none=True)
                pred=model(x)
                if a.stage=="ll":
                    losses={"total":ll_loss(pred,tensor([s[1] for s in subset]),tensor([s[2] for s in subset]))}
                    shapes=list(pred.shape)
                else:
                    targets={k:tensor([s[1][k] for s in subset]) for k in subset[0][1]}
                    losses=compute_ss_losses(*pred,targets,cfg)
                    shapes=[[list(t.shape) for t in branch] for branch in pred]
                losses["total"].backward()
                grads=({name:float(sum(p.grad.detach().square().sum() for p in group.parameters() if p.grad is not None).sqrt())
                        for name,group in model.named_children() if any(p.grad is not None for p in group.parameters())}
                       if not steps else None)
                opt.step()
                steps+=1
                f.write(json.dumps(dict(step=steps,epoch=e+1,lr=lr,shapes=shapes,first_step_gradients=grads,
                                        **{k:float(v.detach()) for k,v in losses.items()}),allow_nan=False)+"\n")
            f.flush()
    torch.save(dict(stage=a.stage,model=model.state_dict(),config=cfg,step=steps,optimizer=opt.state_dict()),out/"model.pt")
    print(f"{a.stage}: {steps} optimizer steps, {out/'model.pt'}")


if __name__=="__main__":
    main()
