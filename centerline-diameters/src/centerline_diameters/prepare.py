import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from .data import clip_manifest
from .train import config_read, dataset, json_write


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    clip=sub.add_parser("clip")
    for key in ("annotations","images","splits","out"):
        clip.add_argument("--"+key,required=True)
    clip.add_argument("--widths",nargs=3,metavar=("CVC","ETT","NGT"),required=True,type=float)
    fixture=sub.add_parser("fixture")
    fixture.add_argument("--config",required=True)
    fixture.add_argument("--out",required=True)
    a=p.parse_args()
    if a.command=="clip":
        if any(x<=0 for x in a.widths):
            p.error("positive diameters are required")
        clip_manifest(a.annotations,a.images,a.splits,a.out,dict(zip(("CVC","ETT","NGT"),a.widths)))
        return
    s=next(r for r in dataset(config_read(a.config)) if r["split"]=="test")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.uint8(s["image"]*255)).save(out/"case.png")
    json_write(out/"clicks.json",[[[0,*s["tips"][0]],[1,*s["tips"][1]]],[[2,*s["polyline"][len(s["polyline"])//2]]]])


if __name__=="__main__":
    main()
