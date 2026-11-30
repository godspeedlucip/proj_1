import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from .clicks import deepest
from .data import prepare_sample
from .infer import Session, load_model
from .train import config_read, dataset, json_write


def metrics(pred,gt):
    p,g=np.asarray(pred,bool),np.asarray(gt,bool)
    tp=(p&g).sum(); den=p.sum()+g.sum()
    dp,dg=binary_dilation(p),binary_dilation(g)
    stp=(dp&g).sum()+(p&dg).sum()-tp
    sd=2*stp+(p&~dg).sum()+(g&~dp).sum()
    hd=max(distance_transform_edt(~p)[g].max(),distance_transform_edt(~g)[p].max()) if p.any() and g.any() else (None if den else 0.)
    return dict(dice=float(2*tp/den) if den else 1.,soft_dice=float(2*stp/sd) if sd else 1.,
                hd=None if hd is None else float(hd),components=label(p)[1])


def recommend_click(pred,gt):
    pos,pp=deepest(gt&~pred); neg,pn=deepest(pred&~gt)
    if not (pos or neg):
        return None
    return (2,*pp) if pos>=neg else (3,*pn)


def summarize_noc(rows,budget):
    checks=[("dice",.85,np.greater_equal),("dice",.9,np.greater_equal),
            ("soft_dice",.9,np.greater_equal),("soft_dice",.95,np.greater_equal),
            ("hd",4,np.less_equal),("hd",3,np.less_equal),("components",2,np.less_equal),("components",1,np.less_equal)]
    out={}
    for name,t,cmp in checks:
        first=next((r["clicks"] for r in rows if r[name] is not None and cmp(r[name],t)),None)
        out[f"{name}_{t}"]=dict(reached=first is not None,first=first,charged_clicks=budget if first is None else first)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",default="test",choices=["train","val","test"])
    a=p.parse_args()
    cfg=config_read(a.config)
    model,mcfg=load_model(a.checkpoint)
    if cfg["domain"]!=mcfg["domain"]:
        raise ValueError("checkpoint has a different data domain")
    budget=cfg.get("eval_budget",8)
    out=[]
    for r in dataset(cfg):
        if r["split"]!=a.split:
            continue
        s=prepare_sample(r,mcfg["shape"])
        session=Session(model,s.image,s.transform,mcfg)
        clicks=[(i,*p) for i,p in enumerate(s.tips)]
        rows=[]
        for n in range(2,budget+1):
            result=session.update(clicks)
            rows.append(dict(clicks=n,additional=n-2,new_clicks=clicks,**metrics(result["mask"],s.mask)))
            nxt=recommend_click(result["mask"],s.mask)
            if nxt is None:
                break
            clicks=[nxt]
        out.append(dict(group_id=r["group_id"],image_id=r["image_id"],object_id=r["object_id"],label_source=r["label_source"],
                        prompt_source="GT simulated endpoints and discrepancy clicks",rounds=rows,noc=summarize_noc(rows,budget)))
    if not out:
        raise ValueError(f"no records for {a.split}")
    agg={k:dict(mean_clicks=float(np.mean([r["noc"][k]["charged_clicks"] for r in out])),
                failed=sum(not r["noc"][k]["reached"] for r in out)/len(out)) for k in out[0]["noc"]}
    target=Path(cfg["output"])/f"evaluation-{a.split}.json"; target.parent.mkdir(parents=True,exist_ok=True)
    json_write(target,dict(protocol=cfg.get("protocol","proxy_protocol"),samples=out,summary=agg))
    print(f"{len(out)} objects: {target}")


if __name__=="__main__":
    main()
