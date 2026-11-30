"""Copy a fixed SYNTAX split and run the pinned CoroSAM COCO converter."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run import PIN, validate


def main():
    import yaml

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--syntax",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--smoke",type=int,help="deterministic first N names from official test only")
    a=p.parse_args()
    root=a.upstream.resolve(strict=True)
    validate(root)
    dst=a.dest.resolve()
    if dst.exists():
        p.error("destination must be new; source images are not modified")
    splits=["test"] if a.smoke else ["train","val","test"]
    counts={}
    for split in splits:
        src=a.syntax/split
        ann=src/"annotations"/f"{split}.json"
        data=json.loads(ann.read_text(encoding="utf-8"))
        imgs=sorted(data["images"],key=lambda item:item["file_name"])
        if a.smoke:
            imgs=imgs[:a.smoke]
        expect=a.smoke or {"train":1000,"val":200,"test":300}[split]
        if len(imgs)!=expect:
            raise ValueError(f"{split} expected {expect} images, got {len(imgs)}")
        ids={i["id"] for i in imgs}
        dest=dst/split
        (dest/"images").mkdir(parents=True)
        (dest/"annotations").mkdir()
        for i in imgs:
            name=i["file_name"]
            if Path(name).name!=name or not name.lower().endswith(".png"):
                raise ValueError("unexpected COCO image path")
            shutil.copyfile(src/"images"/name,dest/"images"/name)
        outdata=dict(data,images=imgs,annotations=[r for r in data["annotations"] if r["image_id"] in ids])
        (dest/"annotations"/ann.name).write_text(json.dumps(outdata),encoding="utf-8")
        counts[split]=expect
    cfg=yaml.safe_load((root/"preprocessing/preprocessing_config.yaml").read_text(encoding="utf-8"))
    # The official converter uses cv2.imread/imwrite; on Windows, relative
    # paths avoid legacy narrow-path handling when the workspace has CJK.
    cfg.update(root_dir=".",tasks=splits)
    (dst/"preprocessing_config.yaml").write_text(yaml.safe_dump(cfg),encoding="utf-8")
    env=dict(os.environ)
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"]=os.pathsep.join(str(Path(q).resolve()) for q in env["PYTHONPATH"].split(os.pathsep))
    subprocess.run([sys.executable,str(root/"preprocessing/convert_coco_to_binary_masks.py")],cwd=dst,env=env,check=True)
    run={}
    for split in splits:
        dest=dst/split
        images=sorted((dest/"images").glob("*.png"))
        masks=sorted((dest/"annotations").glob("*_gt.png"))
        if {path.stem for path in images}!={path.stem.removesuffix("_gt") for path in masks} or len(images)!=counts[split]:
            raise ValueError(f"image/mask pair audit failed for {split}")
        run[split]={"images":len(images),"masks":len(masks)}
    (dst/"prepared.json").write_text(json.dumps({"commit":PIN,"splits":run},indent=2),encoding="utf-8")
    print(json.dumps(run))


if __name__=="__main__":
    main()
