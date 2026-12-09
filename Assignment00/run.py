#!/usr/bin/env python3
import os, platform, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
lines = []
def log(s):
    print(s, flush=True); lines.append(s)
def run(args, timeout=30, threads=None):
    env = os.environ.copy()
    env.pop('OMP_NUM_THREADS', None)
    env.pop('OMP_THREAD_LIMIT', None)
    env['OMP_DYNAMIC'] = 'FALSE'
    if threads is not None: env['OMP_NUM_THREADS'] = str(threads)
    log('\n$ ' + (f'OMP_NUM_THREADS={threads} ' if threads is not None else '') + ' '.join(args))
    t = time.monotonic()
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
        log(p.stdout.rstrip()); log(f'exit={p.returncode}; wall_s={time.monotonic()-t:.4f}')
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b''
        if isinstance(out, bytes): out=out.decode(errors='replace')
        log(out.rstrip()); log(f'TIMEOUT after {timeout}s; possible deadlock (not proof by itself)')
    except OSError as e: log(str(e))

def main():
    log('OpenMP Lab 0 — experimental log (local runs)')
    log(platform.platform())
    if sys.platform == 'darwin':
        for cmd in [['sw_vers'],['sysctl','hw.physicalcpu','hw.logicalcpu','machdep.cpu.brand_string'],['clang++','--version'],['brew','list','--versions','libomp']]: run(cmd)
    run(['./lab0','0'])
    for n in range(1,20):
        if n in (15,16,17,18):
            for repeat in range(3): run(['./lab0',str(n),'512','300'],timeout=60,threads=8)
        elif n in (8,9,12,13):
            for repeat in range(3): run(['./lab0',str(n)],timeout=3,threads=4)
            if n==13: run(['./lab0','13','fixed'],timeout=5,threads=4)
        else: run(['./lab0',str(n)],threads=4)
    log('\nFinished. Intentional race/deadlock examples are not correctness tests.')
    Path('results.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved results.txt')
if __name__=='__main__': main()
