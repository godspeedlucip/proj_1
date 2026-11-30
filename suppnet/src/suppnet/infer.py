import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .data import Resize, crop_context, read_image
from .decode import expectation
from .geometry import stitch
from .landmarks import decode_landmarks
from .train import load_model, write_json


@torch.inference_mode()
def localize(image,model,cfg):
    t=Resize(image.shape,tuple(cfg.get("ll_shape",[256,256])))
    prediction=model(torch.from_numpy(t.image(image)[None,None]))[0].cpu().numpy()
    return decode_landmarks(prediction,t,cfg)


@torch.inference_mode()
def segment(image,main,lesions,model,cfg,keep_patches=False):
    strip,windows=crop_context(image,main,lesions,cfg)
    si=strip.sample(image)
    x=torch.from_numpy(np.stack([si[w.start:w.stop] for w in windows])[:,None])
    pred=[]
    for batch in x.split(cfg.get("inference_batch",8)):
        pixel,b=model(batch)
        if cfg.get("decode_from")=="pixel":
            mask=pixel[-1][:,0].sigmoid()>.5
            q=torch.arange(mask.shape[-1])
            lo=torch.where(mask,q,mask.shape[-1]).min(-1).values
            hi=torch.where(mask,q,-1).max(-1).values
            pair=torch.stack([lo,hi],-1).float()
            pair[lo>=hi]=float("nan")
        else:
            pair=expectation(b[-1]).transpose(1,2)
        pred.extend(pair.cpu().numpy())
    coords=stitch(pred,windows,len(si))
    isfinite=np.isfinite(coords).all(1)
    idx=np.clip(np.floor(np.nan_to_num(coords,nan=0)+.5).astype(int),0,62)
    vm=strip.valid(image.shape)
    r=np.arange(len(coords))
    valid=isfinite & (coords[:,0]<coords[:,1]) & vm[r,idx[:,0]] & vm[r,idx[:,1]]
    mapped=np.full((len(si),2,2),np.nan)
    for j in (0,1):
        mapped[valid,j]=strip.to_image(r[valid],coords[valid,j])
    return dict(strip=strip,coords=coords,xy=mapped,valid=valid,windows=windows,
                predicted_patches=pred if keep_patches else None)


def render(image,result,out,mode):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    strip=result["strip"]; xy=result["xy"]; valid=result["valid"]
    mask=Image.new("L",image.shape[::-1])
    d=ImageDraw.Draw(mask)
    for i in np.flatnonzero(valid[:-1]&valid[1:]):
        d.polygon([tuple(q) for q in xy[i:i+2,0]]+[tuple(q) for q in xy[i:i+2,1][::-1]],fill=255)
    mask.save(out/"mask.png")
    overlay=Image.fromarray((image.clip(0,1)*255).astype("uint8")).convert("RGB")
    d=ImageDraw.Draw(overlay)
    for i in np.flatnonzero(valid[:-1]&valid[1:]):
        d.line([tuple(q) for q in xy[i:i+2,0]],fill=(0,235,120))
        d.line([tuple(q) for q in xy[i:i+2,1]],fill=(255,125,40))
    overlay.save(out/"overlay.png")
    np.savez_compressed(out/"geometry.npz",sample_xy=strip.xy,s_px=strip.s,centerline_xy=strip.center,
                        boundary_xy=xy,valid=valid,strip_cols=result["coords"])
    width=np.linalg.norm(xy[:,0]-xy[:,1],axis=1)
    write_json(out/"contours.json",dict(mode=mode,unit="pixel",coverage=float(valid.mean()),s_px=strip.s.tolist(),
        centerline=strip.center.tolist(),left=[p.tolist() if ok else None for p,ok in zip(xy[:,0],valid)],
        right=[p.tolist() if ok else None for p,ok in zip(xy[:,1],valid)],
        width_px=[float(v) if ok else None for v,ok in zip(width,valid)],valid=valid.tolist(),
        invalid_reason=[None if ok else "out of bounds, folded or crossed contour" for ok in valid],
        windows=[asdict(w) for w in result["windows"]]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=["manual","auto","oracle"])
    p.add_argument("--image",required=True)
    p.add_argument("--controls")
    p.add_argument("--ll-checkpoint")
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    image=read_image(a.image)
    ss,cfg=load_model(a.checkpoint,"ss")
    if a.mode=="auto":
        if a.controls or not a.ll_checkpoint:
            p.error("auto requires --ll-checkpoint and rejects ground-truth/manual controls")
        ll,lcfg=load_model(a.ll_checkpoint,"ll")
        c=localize(image,ll,lcfg)
    else:
        if not a.controls:
            p.error("manual/oracle requires --controls")
        c=json.loads(Path(a.controls).read_text(encoding="utf-8"))
    try:
        if c.get("needs_manual",False):
            raise ValueError("automatic main-vessel peaks do not form one pair")
        result=segment(image,c["main"],c.get("lesions",[]),ss,cfg)
        render(image,result,a.out,a.mode)
    except ValueError as exc:
        out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
        write_json(out/"failure.json",dict(mode=a.mode,reason=str(exc)))
        raise SystemExit(str(exc)) from exc


if __name__=="__main__":
    main()
