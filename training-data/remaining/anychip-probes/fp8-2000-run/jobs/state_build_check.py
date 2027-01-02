#!/usr/bin/env python3
import os, subprocess, time
t0 = time.time()
def prog(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)
DIR = os.path.expanduser('~/fp8-state')
cmd = f'/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o {DIR}/statebench {DIR}/statebench.cpp -lhipblaslt -lamdhip64 2>&1 | grep -E "error:" | head -20'
r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=1200)
prog('errors:\n' + (r.stdout or '(none)'))
prog(f'binary exists: {os.path.exists(DIR + "/statebench")}')
