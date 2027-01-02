#!/usr/bin/env python3
"""Survey B13: why didn't the override move torch? (B12: proof_tn under the
override picks the winners and the NN control is intact, but torch's TF was
identical stock vs override at both shapes.)
Q1: with the env set, which libpath does torch's hipblaslt report using?
Q2: proof_tn loaded against the VENV's bundled libhipblaslt (LD_LIBRARY_PATH):
    what defaults does the bundled host pick on stock tables at both shapes?
Q3: same bundled host + override libpath: does it honor the edited tables?"""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
OVERRIDE = f"{HOME}/hipblaslt-override/library"
VENV = f"{HOME}/torch1201-venv/bin/python"
TLIB = f"{HOME}/torch1201-venv/lib/python3.12/site-packages/torch/lib"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
out(run(f"ls {TLIB} | grep -iE 'hipblas|rocblas' | head; ldd {D}/proof_tn 2>/dev/null | grep -i blas")[1][-700:])
# Q1: torch with override env + logging
SNIP = textwrap.dedent("""
    import torch
    for (M, N, K) in [(1024, 2048, 2048), (512, 4096, 4096)]:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        lin = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.float16)
        _ = lin(x)
    torch.cuda.synchronize()
    print("CALLS DONE")
""")
open("/tmp/b13_torch.py", "w").write(SNIP)
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0",
       "HIPBLASLT_TENSILE_LIBPATH": OVERRIDE, "HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"}
rc, o = run(f"{VENV} /tmp/b13_torch.py > /tmp/b13log.txt 2>&1; grep -E 'LIBPATH|initialize|CALLS' /tmp/b13log.txt | head -8", timeout=900, env=env)
out("== Q1 torch libpath under override env"); out(o[-1200:])
# Q2/Q3: proof_tn against the bundled library
for label, extra in [("bundled-host STOCK tables", {}),
                     ("bundled-host OVERRIDE tables", {"HIPBLASLT_TENSILE_LIBPATH": OVERRIDE})]:
    env2 = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0",
            "LD_LIBRARY_PATH": TLIB, "PT_SKIP_GRADE": "1", "PT_ITERS": "30", "PT_PASSES": "1"}
    env2.update(extra)
    for shape in ["1024 2048 2048", "512 4096 4096"]:
        rc, o = run(f"{D}/proof_tn {shape}", timeout=600, env=env2)
        dl = [l for l in o.splitlines() if l.startswith("DEFAULT") or l.startswith("PASS0") or "ERR" in l or "error" in l.lower()]
        out(f"== Q {label} {shape} rc={rc}: {dl}")
out("B13 DONE")
