import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import dataset, prepared_ss, project_labels, read_image
from .infer import localize, segment
from .train import config_read, load_model, source_id, write_json


def landmarks_metrics(ref, pred,spacing):
    groups=dict()
    for name in ("main","lesions"):
        truth=np.asarray(ref.get(name,[]),float).reshape(-1,2)
        estimate=np.asarray(pred.get(name,[]),float).reshape(-1,2)
        d=cdist(truth,estimate)
        i,j=linear_sum_assignment(d)
        match=dict(zip(i,j))
        prefix="M" if name=="main" else "L"
        for k,p in enumerate(truth):
            label=prefix+("-P" if k%2==0 else "-D")
            groups.setdefault(label,[])
            q=estimate[match[k]] if k in match else None
            px=None if q is None else float(np.linalg.norm(p-q))
            mm=None if q is None or spacing is None else float(np.linalg.norm((p-q)*spacing))
            groups[label].append(dict(error_px=px,error_mm=mm,matched=q is not None,pck_3mm=(mm is not None and mm<3)
                                      if spacing is not None else None))
    return groups


def edge_metrics(p,g,valid):
    return [float(np.mean((p[valid,i]-g[valid,i])**2)) if valid.any() else None for i in range(2)]


def pair_hd(x,y):
    if not len(x) or not len(y):
        return None
    d=cdist(x,y)
    return float(max(d.min(0).max(),d.min(1).max()))


def safe_mean(values):
    v=[x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",default="ss",choices=["ll","ss"])
    p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--ll-checkpoint")
    p.add_argument("--mode",default="oracle",choices=["manual","auto","oracle"])
    p.add_argument("--split",default="test",choices=["train","val","test"])
    a=p.parse_args()
    cfg=config_read(a.config)
    model,mcfg=load_model(a.checkpoint,a.stage)
    if a.stage=="ss" and a.mode=="auto":
        if not a.ll_checkpoint:
            p.error("auto requires --ll-checkpoint")
        ll,llcfg=load_model(a.ll_checkpoint,"ll")
    out=[]
    for r in dataset(cfg):
        if r["stage"]!=a.stage or r["split"]!=a.split:
            continue
        im=read_image(r["image"])
        rec=dict(id=source_id(r),label_source=r["label_source"])
        try:
            if a.stage=="ll":
                prediction=localize(im,model,mcfg)
                rec.update(groups=landmarks_metrics(r,prediction,r.get("spacing_mm_xy")),needs_manual=prediction["needs_manual"])
            else:
                if a.mode=="auto":
                    controls=localize(im,ll,llcfg)
                    if controls["needs_manual"]:
                        raise ValueError("automatic main peaks require manual correction")
                elif a.mode=="manual":
                    if "manual_controls" not in r:
                        raise ValueError("independent manual_controls not present")
                    controls=r["manual_controls"]
                else:
                    controls=r
                s=segment(im,controls["main"],controls.get("lesions",[]),model,mcfg,keep_patches=True)
                strip=s["strip"]
                gt,vg=project_labels(r,strip,im.shape)
                v=vg&s["valid"]
                good=np.flatnonzero(v)
                mse=edge_metrics(s["coords"],gt,v)
                hd=[pair_hd(s["xy"][v,j],strip.to_image(good,gt[v,j])) if len(good) else None for j in (0,1)]
                patch=[]
                for w,pred in zip(s["windows"],s["predicted_patches"]):
                    sl=slice(w.start,w.stop)
                    target=gt[sl]
                    pp=(pred[:,0]<pred[:,1])&np.isfinite(pred).all(1)
                    vp=vg[sl]&pp
                    rp=np.flatnonzero(vp)
                    patch.append(dict(start=w.start,stop=w.stop,mse_px2=edge_metrics(pred,target,vp),
                                      hd_px=[pair_hd(strip.to_image(rp+w.start,pred[rp,j]),
                                                     strip.to_image(rp+w.start,target[rp,j])) if len(rp) else None
                                             for j in (0,1)],valid_rate=float(vp.mean())))
                ds=None
                region=r.get("ds_lesion_xy")
                if (len(good) and r.get("reference_diameter_mm",0)>0 and r.get("spacing_mm_xy")
                        and r.get("lesion_ds_pct") is not None and np.shape(region)==(2,2)):
                    lo,hi=sorted(strip.project(region)[:,0])
                    lesion=good[(good>=lo)&(good<=hi)]
                    if len(lesion):
                        widths=np.linalg.norm((s["xy"][lesion,0]-s["xy"][lesion,1])*r["spacing_mm_xy"],axis=1)
                        ds=float(abs(100*(1-widths.min()/r["reference_diameter_mm"])-r["lesion_ds_pct"]))
                rec.update(mse_px2=mse,hd_px=hd,patches=patch,valid_rate=float(v.mean()),ds_error_pct=ds,
                           point_source=a.mode,successful=bool(v.any()))
        except ValueError as exc:
            rec.update(failure=str(exc),successful=False)
        out.append(rec)
    if not out:
        raise ValueError(f"no {a.stage} records for {a.split}")
    if a.stage=="ll":
        summary={}
        for k in ("M-P","M-D","L-P","L-D"):
            rows=[v for item in out for v in item.get("groups",{}).get(k,[])]
            summary[k]=dict(n=len(rows),mae_mm=safe_mean([r["error_mm"] for r in rows]),
                            mae_px=safe_mean([r["error_px"] for r in rows]),
                            pck_3mm=safe_mean([r["pck_3mm"] for r in rows]),missing_rate=safe_mean([not r["matched"] for r in rows]))
    else:
        summary=dict(mse_px2=[safe_mean([r["mse_px2"][j] for r in out if "mse_px2" in r]) for j in (0,1)],
                     hd_px=[safe_mean([r["hd_px"][j] for r in out if "hd_px" in r]) for j in (0,1)],
                     valid_rate=safe_mean([r.get("valid_rate",0.) for r in out]),
                     failure_rate=safe_mean([not r.get("successful",False) for r in out]),
                     ds_error_pct=safe_mean([r.get("ds_error_pct") for r in out]))
    folder=Path(cfg.get(a.stage,{}).get("output",cfg["output"]))/a.stage
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/f"evaluation-{a.split}-{a.mode if a.stage=='ss' else 'll'}.json"
    write_json(target,dict(protocol=cfg.get("protocol","proxy_protocol"),cases=out,summary=summary))
    print(f"{len(out)} samples: {target}")


if __name__=="__main__":
    main()
