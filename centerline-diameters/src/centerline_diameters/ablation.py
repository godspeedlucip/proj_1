import argparse
from pathlib import Path
import subprocess
import sys

import yaml
from .train import config_read


def main():
    p=argparse.ArgumentParser(description="Replay a fixed split with different numbers of centerline points.")
    p.add_argument("--config",required=True)
    p.add_argument("--counts",nargs="+",type=int,default=[17,33,65])
    a=p.parse_args()
    base=config_read(a.config)
    for n in a.counts:
        cfg=dict(base,landmarks=n,output=f"{base['output']}-points{n}")
        out=Path(cfg["output"]); out.mkdir(parents=True,exist_ok=True)
        path=out/"config.yaml"; path.write_text(yaml.safe_dump(cfg),encoding="utf-8")
        subprocess.run([sys.executable,"-m","centerline_diameters.train","--config",str(path)],check=True)
        subprocess.run([sys.executable,"-m","centerline_diameters.evaluate","--config",str(path),
                        "--checkpoint",str(out/"model.pt")],check=True)


if __name__=="__main__":
    main()
