"""Run one sequential lane of the paired experiment on a specified idle GPU."""
import fcntl
import os
import re
import subprocess
import sys
import time

from . import cohort as c
from .cli import SEEDS

ENTRY = c.REPO/'regression_unet/launch.py'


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
    if not re.fullmatch(r'cuda:\d+',device):
        raise ValueError('--device must be cuda:<physical GPU index>')
    logs = c.ROOT/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    arms = [('off','points'),('pair','geometry')][lane]
    idx = device.split(':')[1]
    with (logs/f'{stage}_lane{lane}.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (logs/f'{stage}_lane{lane}.pid').write_text(str(os.getpid())+'\n')
        for seed in (SEEDS if stage=='train' else (None,)):
            for arm in arms:
                wait_for_idle(idx)
                tag = f'{stage}_{arm}' + (f'_{seed}' if seed else '')
                cmd = [sys.executable,'-u',str(ENTRY),'marker4006',
                       '--project-root',str(c.PROJECT),'--store',str(c.STORE),
                       '--run-dir',str(c.ROOT),'--report-dir',str(c.OUT),
                       stage,'--arm',arm,'--device',device]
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
