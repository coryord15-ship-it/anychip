#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 7, state_recon: environment capability checks for STATE labs.
Everything read-only / compile-to-scratch. Prints one line per check."""
import json, shutil, subprocess, time
t0 = time.time()
def prog(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)

# 1. hipcc compile test of the campaign fp8bench source (headers present?)
src = os.path.expanduser('~/fp8bench-src.cpp')
have_src = os.path.exists(os.path.expanduser('~/fp8-hammer/fp8bench.cpp'))
prog(f'fp8bench source on PC home: {have_src}')
# source lives in the VM workspace; the PC copy used by build_smoke was at ~/fp8-hammer/
# try compiling a minimal hipblaslt include probe instead (settles the header question)
probe = os.path.expanduser('~/state_recon_probe.cpp')
with open(probe, 'w') as f:
    f.write('#include <hipblaslt/hipblaslt.h>\n#include <hipblaslt/hipblaslt-ext.hpp>\nint main(){return 0;}\n')
r = subprocess.run(['/opt/rocm/bin/hipcc', '-O0', '--offload-arch=gfx1201', '-o',
                    os.path.expanduser('~/state_recon_probe'), probe],
                   capture_output=True, text=True, timeout=600)
prog(f'hipblaslt header compile: rc={r.returncode} err_tail={r.stderr[-200:]!r}')

# 2. env vars the library reads (strings on libhipblaslt)
import glob
libs = glob.glob('/opt/rocm/lib/libhipblaslt.so*') + glob.glob('/opt/rocm/lib/libhipblaslt/lib/*.so*')
prog(f'libhipblaslt paths: {libs[:3]}')
if libs:
    r = subprocess.run(['bash', '-c', f'strings {libs[0]} | grep -E "^(HIPBLASLT|TENSILE|ROCBLASLT)_[A-Z_]+$" | sort -u | head -40'],
                       capture_output=True, text=True, timeout=120)
    prog('env vars in libhipblaslt: ' + ' | '.join(r.stdout.split()))

# 3. tools present
for tool in ('rocprofv3', 'rocprof', 'gdb', 'compute-sanitizer', 'rocm-smi', 'hipcc'):
    prog(f'tool {tool}: {shutil.which(tool) or [p for p in glob.glob(f"/opt/rocm/bin/{tool}")]}')

# 4. venv / build inventory
r = subprocess.run(['bash', '-c', 'ls -d ~/*/ -d /opt/rocm* 2>/dev/null; ls ~ | head -40; ls ~/hipblaslt-gfx1201-install 2>/dev/null | head'],
                   capture_output=True, text=True, timeout=60)
prog('home/opt inventory: ' + ' | '.join(r.stdout.split())[:1500])

# 5. torch capability probes
import torch
prog(f'torch {torch.__version__} device {torch.cuda.get_device_name(0)}')
E4 = torch.float8_e4m3fn
def smm(a, b, sa=1.0, sb=1.0):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
# batched _scaled_mm?
try:
    a = (torch.randn(4, 64, 128, device='cuda') * 0.1).to(E4)
    b = (torch.randn(4, 32, 128, device='cuda') * 0.1).to(E4)
    o = smm(a, b)
    torch.cuda.synchronize()
    prog(f'batched _scaled_mm: OK out={tuple(o.shape)}')
except Exception as e:
    prog(f'batched _scaled_mm: FAIL {type(e).__name__} {str(e)[:200]}')
# memory fraction
try:
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    prog('set_per_process_memory_fraction: OK')
    torch.cuda.set_per_process_memory_fraction(1.0, 0)
except Exception as e:
    prog(f'set_per_process_memory_fraction: FAIL {type(e).__name__} {str(e)[:150]}')
# MemPool
try:
    mp = torch.cuda.MemPool()
    prog(f'torch.cuda.MemPool: OK {mp}')
except Exception as e:
    prog(f'torch.cuda.MemPool: FAIL {type(e).__name__} {str(e)[:150]}')
# stream priority range
try:
    prog(f'stream_priority_range: {torch.cuda.stream_priority_range()}')
except Exception as e:
    prog(f'stream_priority_range: FAIL {type(e).__name__} {str(e)[:150]}')
# memory history recording
try:
    torch.cuda.memory._record_memory_history(True)
    torch.cuda.memory._record_memory_history(False)
    prog('memory _record_memory_history: OK')
except Exception as e:
    prog(f'memory _record_memory_history: FAIL {type(e).__name__} {str(e)[:150]}')
# hip graphs basic
try:
    a = (torch.randn(64, 128, device='cuda') * 0.1).to(E4)
    b = (torch.randn(32, 128, device='cuda') * 0.1).to(E4)
    for _ in range(3): smm(a, b)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = smm(a, b)
    g.replay(); torch.cuda.synchronize()
    prog('torch.cuda graph capture of _scaled_mm: OK')
except Exception as e:
    prog(f'torch.cuda graph capture: FAIL {type(e).__name__} {str(e)[:200]}')
prog('recon done')
