import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from .data import arcade_manifest,dataset
from .train import config_read,write_json


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    ac=sub.add_parser("arcade")
    ac.add_argument("--syntax",required=True)
    ac.add_argument("--out",required=True,type=Path)
    ac.add_argument("--limit",type=int,default=12)
    fixture=sub.add_parser("fixture")
    fixture.add_argument("--config",required=True)
    fixture.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.command=="arcade":
        a.out.parent.mkdir(parents=True,exist_ok=True)
        arcade_manifest(a.syntax,a.out,a.limit)
        return
    r=next(r for r in dataset(config_read(a.config)) if r["stage"]=="ss" and r["split"]=="test")
    a.out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.uint8(r["image"]*255)).save(a.out/"case.png")
    write_json(a.out/"controls.json",dict(main=r["main"],lesions=r["lesions"],source="synthetic ground truth"))


if __name__=="__main__":
    main()
