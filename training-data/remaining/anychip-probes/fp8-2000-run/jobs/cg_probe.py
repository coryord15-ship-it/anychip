#!/usr/bin/env python3
import subprocess, os
W = os.path.expanduser('~/fp8codegen')
def run(cmd, tmo=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo)
    return p.stdout + p.stderr
print(run(f'ls -la {W}'), flush=True)
print(run(f'hipcc -O3 --offload-arch=gfx1201 --cuda-device-only -S {W}/cvt.cpp -o {W}/dev.s -DNOBENCH 2>&1 | tail -3; ls -la {W}/dev.s; grep -c s_endpgm {W}/dev.s; grep -n "cvt_e4m3" {W}/dev.s | head -4'), flush=True)
out = run(f'hipcc -O3 --offload-arch=gfx1201 {W}/cvt.cpp -o {W}/cvt_run_probe 2>&1 | tail -6')
print('BUILD:', out[-1200:], flush=True)
print('exe exists:', os.path.exists(f'{W}/cvt_run_probe'), flush=True)
print('DONE', flush=True)
