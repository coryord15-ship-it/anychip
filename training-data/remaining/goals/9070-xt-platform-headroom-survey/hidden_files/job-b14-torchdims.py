#!/usr/bin/env python3
"""Survey B14: capture torch's FULL hipblaslt log for one FP16 linear per shape
(layout rows/cols/ld, desc attrs, heuristic, matmul) to pin the exact problem
torch issues — B13 proved the override loads and the bundled host honors the
edited tables, yet B12's in-torch TF didn't move, so torch's problem key
probably differs from proof_tn's (operand swap / different M,N mapping)."""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
VENV = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
SNIP = textwrap.dedent("""
    import torch, sys
    M, N, K = map(int, sys.argv[1:4])
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    lin = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.float16)
    _ = lin(x); torch.cuda.synchronize()
    print("CALL DONE")
""")
open("/tmp/b14_torch.py", "w").write(SNIP)
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0", "HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"}
for shape in ["1024 2048 2048", "512 4096 4096"]:
    rc, o = run(f"{VENV} /tmp/b14_torch.py {shape} > /tmp/b14log.txt 2>&1; grep -E 'layout_create|DESC_|heuristic|matmul\\]|CALL' /tmp/b14log.txt | head -26", timeout=900, env=env)
    out(f"== torch problem for linear {shape}")
    out(o[-2600:])
out("B14 DONE")
