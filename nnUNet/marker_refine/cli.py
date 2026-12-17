"""Pair-conditioned residual refinement for the current 407-patient 400_6."""
import argparse
import fcntl
import os
from pathlib import Path

from . import cohort as c

ARMS = ('off','points','geometry','pair')
SEEDS = (4101,4102,4103)
EPOCHS = 80


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('audit')
    sub.add_parser('test')
    sub.add_parser('summarize')
    sub.add_parser('verify')
    for cmd in ('prepare','smoke','train','evaluate','predict','diagnostics'):
        p = sub.add_parser(cmd)
        p.add_argument('--device',required=True)
        if cmd in ('train','smoke','predict'):
            p.add_argument('--arm',choices=ARMS,required=True)
        if cmd in ('train','predict'):
            p.add_argument('--seed',type=int,default=SEEDS[0])
        if cmd == 'train':
            p.add_argument('--resume',action='store_true')
        if cmd == 'predict':
            p.add_argument('--image',type=Path,required=True)
            p.add_argument('--xy',type=float,nargs=4)
            p.add_argument('--out',type=Path,required=True)
    args = parser.parse_args(argv)
    if args.cmd == 'test':
        import pytest
        raise SystemExit(pytest.main([str(c.HERE/'test_refine.py'),'-q']))
    if args.cmd == 'verify':
        from .verify import verify
        return verify()
    if args.cmd == 'summarize':
        os.environ.setdefault('MPLCONFIGDIR',str(c.ROOT/'mpl'))
        from .report import summarize
        from .plot import figures, example
        summarize()
        figures()
        example('geometry')
        return example()
    if args.cmd == 'audit':
        c.audit()
        return c.verify_geometry()
    from phase2_joint import setup
    tag = '_'.join(str(s) for s in (args.cmd,getattr(args,'arm',None),getattr(args,'seed',None)) if s is not None)
    logs = c.ROOT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    with (logs/(tag+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (logs/(tag+'.pid')).write_text(str(os.getpid())+'\n')
        device = setup(args.device, root=c.ROOT)
        # Keep the original 400_6 precision settings after selecting the GPU.
        import torch
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = False
        if args.cmd == 'prepare':
            from .stage1 import prepare
            return prepare(device)
        if args.cmd in ('smoke','train'):
            from .train import run
            return run(device,args)
        if args.cmd == 'diagnostics':
            from .diagnostics import run
            return run(device)
        from .evaluate import evaluate, predict
        return evaluate(device) if args.cmd == 'evaluate' else predict(device,args)
