#!/usr/bin/env python3
"""Survey B3: identify torch's BLAS backend for FP16 linear on gfx1201.
Default vs preferred_blas_library('hipblaslt'), each x stock/override env,
at the Dec-11 known-bad shape 1024x2048x2048. Plus hipblaslt logging probe."""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
VENV = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
BASE = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
SNIP = textwrap.dedent("""
    import torch, statistics, sys
    mode = sys.argv[1]
    if mode == "lt":
        torch.backends.cuda.preferred_blas_library("hipblaslt")
    x = torch.randn(1024, 2048, device="cuda", dtype=torch.float16)
    lin = torch.nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.float16)
    ref = (x.double() @ lin.weight.double().t())
    got = lin(x)
    rel = (got.double() - ref).norm() / ref.norm()
    print(f"GRADE rel={rel:.2e}")
    for _ in range(10): _ = lin(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        s = torch.cuda.Event(enable_timing=True); e2 = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20): _ = lin(x)
        e2.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e2) / 20)
    med = statistics.median(ts)
    print(f"TF {2*1024*2048*2048/med/1e9:.1f}  ({med:.4f} ms) mode={mode}")
""")
open("/tmp/b3_torch.py", "w").write(SNIP)
for label, mode, extra in [
    ("default/STOCK", "def", {}),
    ("default/OVERRIDE", "def", {"HIPBLASLT_TENSILE_LIBPATH": f"{HOME}/hipblaslt-override/library"}),
    ("hipblaslt/STOCK", "lt", {}),
    ("hipblaslt/OVERRIDE", "lt", {"HIPBLASLT_TENSILE_LIBPATH": f"{HOME}/hipblaslt-override/library"}),
]:
    env = dict(BASE); env.update(extra)
    rc, o = run(f"{VENV} /tmp/b3_torch.py {mode} 2>&1 | grep -E 'GRADE|TF '", timeout=600, env=env)
    out(f"{label}: rc={rc} {o.strip()}")
# logging probe: does hipblaslt log its picks?
env = dict(BASE); env.update({"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"})
rc, o = run(f"{VENV} /tmp/b3_torch.py lt 2>&1 | grep -iE 'hipblas|tensile|solution|algo' | head -12", timeout=600, env=env)
out(f"hipblaslt log probe rc={rc}: {o.strip()[:900] if o.strip() else '(no log lines)'}")
out("B3 DONE")
