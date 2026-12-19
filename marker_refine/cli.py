"""Pair-conditioned residual refinement for the current 407-patient 400_6."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess

from . import cohort as c

ARMS = ('off','points','geometry','pair')
SEEDS = (4101,4102,4103)
EPOCHS = 80


def setup(device):
    """Expose exactly the chosen physical GPU to this process."""
    for name, folder in (('nnUNet_raw', 'raw'), ('nnUNet_preprocessed', 'preprocessed'),
                         ('nnUNet_results', 'results')):
        os.environ[name] = str(c.ROOT / folder)
    os.environ['nnUNet_compile'] = 'false'
    match = re.fullmatch(r'cuda:(\d+)', device)
    if not match:
        raise ValueError('--device must be cuda:<physical GPU index>')
    uuid = subprocess.check_output(['nvidia-smi', '--id=' + match[1], '--query-gpu=uuid',
                                    '--format=csv,noheader'], text=True).strip()
    if not re.fullmatch(r'GPU-[a-zA-Z0-9-]+', uuid):
        raise RuntimeError(f'Invalid device UUID {uuid!r}')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Cannot see selected GPU')
    torch.set_num_threads(2)
    print(f'Physical {device} ({uuid}), process cuda:0, {torch.cuda.get_device_name(0)}', flush=True)
    return torch.device('cuda', 0)


def main(argv=None):
    if not __debug__:
        raise RuntimeError('Run without -O to enable experiment integrity checks')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,help='Root of the project data and reference files')
    parser.add_argument('--store',type=Path,help='Archive containing the phase2_400_6* folders')
    parser.add_argument('--run-dir',type=Path,help='Cache, checkpoints and logs for an independent run')
    parser.add_argument('--report-dir',type=Path,help='Evaluation tables and figures')
    sub = parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('audit')
    sub.add_parser('test')
    sub.add_parser('summarize')
    sub.add_parser('verify')
    p = sub.add_parser('queue',help='Run one lane of paired smoke tests or training')
    p.add_argument('stage',choices=['smoke','train'])
    p.add_argument('--lane',type=int,choices=(0,1),required=True)
    p.add_argument('--device',required=True)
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
    c.configure(args.project_root, args.store, args.run_dir, args.report_dir)
    if args.cmd == 'queue':
        from .queue import run
        return run(args.lane,args.device,args.stage)
    if args.cmd == 'test':
        import pytest
        raise SystemExit(pytest.main([str(c.REPO/'test_refine.py'),'-q','-p','no:cacheprovider']))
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
    tag = '_'.join(str(s) for s in (args.cmd,getattr(args,'arm',None),getattr(args,'seed',None)) if s is not None)
    logs = c.ROOT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    with (logs/(tag+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (logs/(tag+'.pid')).write_text(str(os.getpid())+'\n')
        device = setup(args.device)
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
