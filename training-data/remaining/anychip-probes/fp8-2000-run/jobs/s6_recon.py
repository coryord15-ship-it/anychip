#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 6 recon: what can LAYOUT/EDGE lane legs reach?
- fp8bench (wave-4/Hammer direct hipBLASLt C++ harness) still on disk?
- hipblasLt.h / rocblas.h anywhere?
- torch _scaled_mm capability matrix: profiler kernel names, batched 3D,
  K=0, scale layouts, bf16 scales, out_dtype variants, non-contiguous ops.
Per-section checkpointing to ~/fp8-2000-run-out/s6_recon.json."""
import json, time, subprocess
import numpy as np
import torch

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/s6_recon.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=str)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

# ---------- filesystem ----------
fs = {}
for pat in ('fp8bench*', 'hipblasLt.h', 'rocblas.h', 'hipblaslt*.h'):
    r = subprocess.run(['bash', '-c', f"find /opt /usr /home -name '{pat}' 2>/dev/null | head -5"],
                       capture_output=True, text=True, timeout=120)
    fs[pat] = r.stdout.strip().splitlines()
r = subprocess.run(['bash', '-c', "ls ~/fp8-2000-run-out/ 2>/dev/null; ls ~ | head -40"],
                   capture_output=True, text=True, timeout=60)
fs['home_listing'] = r.stdout
R['filesystem'] = fs
prog(f'fs: fp8bench={fs["fp8bench*"]} hlt_h={fs["hipblasLt.h"]}')

assert torch.cuda.is_available()
dev = 'cuda'
R['device'] = torch.cuda.get_device_name(0)
R['torch'] = torch.__version__
prog(f'device {R["device"]} torch {R["torch"]}')

def tn_gemm(a, b_nk, sa=1.0, sb=1.0, out_dtype=torch.float32):
    """a (M,K) row-major; b_nk (N,K) row-major -> TN via on-device .t()."""
    bb = b_nk.to(dev).t()
    return torch._scaled_mm(a.to(dev), bb,
                            scale_a=torch.tensor(float(sa), device=dev),
                            scale_b=torch.tensor(float(sb), device=dev),
                            out_dtype=out_dtype)

rng = np.random.default_rng(600)
M, K, N = 256, 512, 256
A = torch.tensor(rng.standard_normal((M, K)), dtype=torch.float64).to(torch.float8_e4m3fn)
Bnk = torch.tensor(np.ascontiguousarray(rng.standard_normal((N, K))), dtype=torch.float64).to(torch.float8_e4m3fn)

# ---------- profiler kernel names for a TN _scaled_mm ----------
try:
    for _ in range(3): tn_gemm(A, Bnk)
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        out = tn_gemm(A, Bnk)
        torch.cuda.synchronize()
    names = sorted({e.name for e in prof.key_averages() if e.device_type is not None or 'gemm' in e.name.lower() or 'Cijk' in e.name})
    R['profiler_tn'] = {'kernel_names': [e.name for e in prof.key_averages()], 'out_shape': list(out.shape)}
    prog(f'profiler kernels: {[e.name for e in prof.key_averages()][:6]}')
except Exception as e:
    R['profiler_tn'] = {'error': repr(e)}
    prog(f'profiler failed: {e!r}')

# ---------- capability matrix ----------
cap = {}
def trial(key, fn):
    try:
        o = fn(); torch.cuda.synchronize()
        cap[key] = {'ok': True, 'shape': list(o.shape) if hasattr(o, 'shape') else str(type(o))}
    except Exception as e:
        cap[key] = {'ok': False, 'error': repr(e)[:220]}
    prog(f'cap {key}: {cap[key]}')

# batched 3D
Ab = torch.stack([A, A]); Bbnb = torch.stack([Bnk, Bnk])
trial('batched_3d', lambda: torch._scaled_mm(Ab.to(dev), Bbnb.to(dev).transpose(1, 2).contiguous().transpose(1, 2),
      scale_a=torch.tensor(1.0, device=dev), scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32))
# K = 0
A0 = torch.empty((M, 0), dtype=torch.float8_e4m3fn); B0 = torch.empty((N, 0), dtype=torch.float8_e4m3fn)
trial('k_zero', lambda: tn_gemm(A0, B0))
# scale layouts: per-row (M,1), per-col (1,N) on B side, 2D block scales
def scale_layout(kind):
    a = A.to(dev); b = Bnk.to(dev).t()
    if kind == 'row_a':
        sa = torch.rand((M, 1), device=dev) + 0.5; sb = torch.tensor(1.0, device=dev)
    elif kind == 'col_b_as_row':
        sa = torch.tensor(1.0, device=dev); sb = torch.rand((1, N), device=dev) + 0.5
    elif kind == 'block2d':
        sa = torch.rand((M // 32, K // 32), device=dev) + 0.5; sb = torch.rand((N // 32, K // 32), device=dev) + 0.5
    elif kind == 'vec_k_a':
        sa = torch.rand((1, K), device=dev) + 0.5; sb = torch.tensor(1.0, device=dev)
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.float32)
for kind in ('row_a', 'col_b_as_row', 'block2d', 'vec_k_a'):
    trial(f'scale_{kind}', lambda k=kind: scale_layout(k))
# bf16 scales
trial('scale_bf16', lambda: torch._scaled_mm(A.to(dev), Bnk.to(dev).t(),
      scale_a=torch.tensor(1.0, device=dev, dtype=torch.bfloat16),
      scale_b=torch.tensor(1.0, device=dev, dtype=torch.bfloat16), out_dtype=torch.float32))
# out_dtype variants
trial('out_fp8', lambda: tn_gemm(A, Bnk, out_dtype=torch.float8_e4m3fn))
trial('out_bf16', lambda: tn_gemm(A, Bnk, out_dtype=torch.bfloat16))
trial('out_fp16', lambda: tn_gemm(A, Bnk, out_dtype=torch.float16))
# non-contiguous A (row slice of a bigger tensor)
Abig = torch.tensor(rng.standard_normal((M * 2, K)), dtype=torch.float64).to(torch.float8_e4m3fn)
trial('noncontig_a_rowslice', lambda: tn_gemm(Abig[::2], Bnk))
# strided A (column slice -> non-contiguous)
AbigK = torch.tensor(rng.standard_normal((M, K * 2)), dtype=torch.float64).to(torch.float8_e4m3fn)
trial('noncontig_a_colslice', lambda: tn_gemm(AbigK[:, ::2].contiguous(), Bnk))
trial('noncontig_a_colslice_raw', lambda: tn_gemm(AbigK[:, ::2], Bnk))
# NN attempt: B as (K,N) row-major passed directly
Bkn = torch.tensor(rng.standard_normal((K, N)), dtype=torch.float64).to(torch.float8_e4m3fn)
trial('nn_direct', lambda: torch._scaled_mm(A.to(dev), Bkn.to(dev),
      scale_a=torch.tensor(1.0, device=dev), scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32))
# A transposed requirement: A as (K,M) col-major style
trial('a_colmajor', lambda: torch._scaled_mm(A.to(dev).t().contiguous().t(), Bnk.to(dev).t(),
      scale_a=torch.tensor(1.0, device=dev), scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32))
R['capability'] = cap
prog('capability matrix done')

# ---------- hipblaslt logging env ----------
try:
    code = ("import os,sys; sys.path.insert(0, os.path.expanduser('~/torch211-venv/lib/python3.12/site-packages'))\n"
            "import torch\n"
            "a=torch.randn(64,64).to(torch.float8_e4m3fn).cuda(); b=torch.randn(64,64).to(torch.float8_e4m3fn).cuda()\n"
            "o=torch._scaled_mm(a, b.t(), scale_a=torch.tensor(1.0,device='cuda'), scale_b=torch.tensor(1.0,device='cuda'), out_dtype=torch.float32)\n"
            "torch.cuda.synchronize(); print('LOGTEST OK')\n")
    env = dict(os.environ); env['HIPBLASLT_LOG_MASK'] = '1'; env['HIPBLASLT_LOG_LEVEL'] = '5'
    r = subprocess.run([_VENV, '-c', code], capture_output=True, text=True, timeout=300, env=env)
    R['hipblaslt_log'] = {'rc': r.returncode, 'stdout_tail': r.stdout[-400:], 'stderr_tail': r.stderr[-1200:]}
    prog(f'hipblaslt log test rc={r.returncode} stderr_len={len(r.stderr)}')
except Exception as e:
    R['hipblaslt_log'] = {'error': repr(e)}
    prog(f'log test failed {e!r}')

prog('S6 RECON DONE')
