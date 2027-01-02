#!/usr/bin/env python3
import subprocess, time
def out(s=""): print(s, flush=True)
p=subprocess.Popen("nice -n 10 cmake --build ~/miopen-gfx1010-build -j1 2>&1 | tail -40", shell=True, stdout=subprocess.PIPE, text=True)
t0=time.time()
try:
    o,_=p.communicate(timeout=3000)
except subprocess.TimeoutExpired:
    p.kill(); o="TIMEOUT3000"
out("J1_TAIL "+o[-3500:])
out("[done] miopen-buildj1")
