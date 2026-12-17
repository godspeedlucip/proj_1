"""Run one sequential lane of the paired experiment on a specified idle GPU."""
from pathlib import Path
import argparse
import fcntl
import os
import subprocess
import sys
import time

from . import cohort as c
from .cli import SEEDS

ENTRY = c.PROJECT/'model_networks/phase2/regression_unet/launch.py'


def wait_for_idle(idx):
    for _ in range(180):
        line = subprocess.check_output(['nvidia-smi','--id='+idx,'--query-gpu=index,uuid,memory.used,memory.total',
                                      '--format=csv,noheader,nounits'],text=True)
        index,uid,used,total = [s.strip() for s in line.split(',')]
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if uid not in apps and int(used)<1024 and int(total)-int(used)>28000:
            print('Available',line,flush=True)
            return
        print('Device in use',index,used,flush=True)
        time.sleep(20)
    raise RuntimeError('Device not free')


def run(lane,device,stage):
    logs = c.ROOT/'logs'
    arms = [('off','points'),('pair','geometry')][lane]
    idx = device.split(':')[1]
    with (logs/f'{stage}_lane{lane}.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (logs/f'{stage}_lane{lane}.pid').write_text(str(os.getpid())+'\n')
        for seed in (SEEDS if stage=='train' else (None,)):
            for arm in arms:
                wait_for_idle(idx)
                tag = f'{stage}_{arm}' + (f'_{seed}' if seed else '')
                cmd = [sys.executable,'-u',str(ENTRY),'marker4006',stage,'--arm',arm,'--device',device]
                if seed:
                    cmd.extend(['--seed',str(seed)])
                log = logs/(tag+'.log')
                if seed and (c.ROOT/'runs'/str(seed)/arm/'config.json').exists():
                    raise FileExistsError(tag)
                with log.open('a') as stream:
                    child = subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
                    print(time.ctime(),tag,device,child.pid,flush=True)
                    (logs/(tag+'.pid')).write_text(str(child.pid)+'\n')
                    rc = child.wait()
                    if rc:
                        raise RuntimeError((tag,rc))
                    print(time.ctime(),tag,'done',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','train'])
    parser.add_argument('--lane',type=int,choices=(0,1),required=True)
    parser.add_argument('--device',required=True)
    args = parser.parse_args()
    run(args.lane,args.device,args.stage)
