import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .clicks import encode_clicks
from .data import Resize, read_gray
from .geometry import decode_landmarks, paint
from .model import feedback
from .train import json_write, make_model


class Session:
    def __init__(self,model,image,transform,cfg):
        self.model=model
        self.image=torch.from_numpy(image[None]).to(next(model.parameters()).device)
        self.transform=transform
        self.cfg=cfg
        self.previous=None
        self.clicks=[]

    @torch.inference_mode()
    def update(self, clicks):
        self.clicks.extend(clicks)
        enc=encode_clicks(self.clicks,self.transform.shape,self.cfg.get("click_radius",3))
        out=self.model(self.image,torch.from_numpy(enc[None]).to(self.image.device),self.previous)
        self.previous=feedback(out)
        points=decode_landmarks(out[0])[0].cpu().numpy()
        distance=out[1][0,0].cpu().numpy()
        mask,p,r=paint(points,distance)
        return dict(points=points,distance=distance,mask=mask,brush_points=p,radii=r)


def load_model(path):
    ck=torch.load(path,map_location="cpu")
    cfg=ck["config"]
    torch.set_num_threads(cfg.get("threads",4))
    m=make_model(cfg)
    m.load_state_dict(ck["model"])
    return m.eval(),cfg


def main():
    p=argparse.ArgumentParser()
    for name in ("image","clicks","checkpoint","out"):
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    m,cfg=load_model(a.checkpoint)
    gray=read_gray(a.image)
    transform=Resize(gray.shape,tuple(cfg["shape"]))
    session=Session(m,np.repeat(transform.array(gray,1)[None],3,axis=0),transform,cfg)
    rounds=json.loads(Path(a.clicks).read_text(encoding="utf-8"))
    if not rounds or sorted(c[0] for c in rounds[0])!=[0,1] or any(
            len(row)!=1 or row[0][0] not in (2,3) for row in rounds[1:]):
        raise ValueError("need two ordered tips in round 0 and one correction per following round")
    trace=[]
    for round_ in rounds:
        clicks=[(channel,*transform.forward([x,y])) for channel,x,y in round_]
        result=session.update(clicks)
        trace.append(dict(clicks=round_,centerline_xy=transform.inverse(result["points"]).tolist()))
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    inverse=Resize(transform.shape,transform.original)
    mask=inverse.array(result["mask"],0)
    Image.fromarray(mask.astype(np.uint8)*255).save(out/"mask.png")
    rgb=np.repeat(np.uint8(np.clip(gray,0,1)*255)[...,None],3,axis=2); rgb[mask,0]=255
    Image.fromarray(rgb).save(out/"overlay.png")
    np.savez_compressed(out/"geometry.npz",distance_model_px=result["distance"],radius_model_px=result["radii"],
                        diameter_model_px=2*result["radii"],brush_xy=transform.inverse(result["brush_points"]))
    json_write(out/"interaction.json",dict(rounds=trace,image_shape=gray.shape,model_shape=transform.shape,
                                            model_per_image_xy=transform.scale.tolist()))


if __name__=="__main__":
    main()
