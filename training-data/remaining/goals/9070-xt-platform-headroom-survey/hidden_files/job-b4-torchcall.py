#!/usr/bin/env python3
"""Survey B4: torch's exact hipBLASLt call (full log: transa/transb, heuristic,
libpath) + bundled-vs-system Tensile table comparison for gfx1201 FP16."""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
VENV = f"{HOME}/torch1201-venv/bin/python"
BUNDLED = f"{HOME}/torch1201-venv/lib/python3.12/site-packages/torch/lib/hipblaslt/library"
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
    import torch
    x = torch.randn(1024, 2048, device="cuda", dtype=torch.float16)
    lin = torch.nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.float16)
    _ = lin(x); torch.cuda.synchronize()
    print("ONE CALL DONE")
""")
open("/tmp/b4_torch.py", "w").write(SNIP)
env = dict(BASE); env.update({"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"})
rc, o = run(f"{VENV} /tmp/b4_torch.py > /tmp/b4log.txt 2>&1; grep -E 'TRANSA|TRANSB|LIBPATH|heuristic|algo|Solution|solution|Kernel|grid|workspace' /tmp/b4log.txt | head -30", timeout=600, env=env)
out("== torch call log (filtered)")
out(o[-3000:])
out("== bundled library: gfx1201 HH files")
out(run(f"ls {BUNDLED} | grep -E 'HH.*gfx1201.*\\.dat' | head -20; ls {BUNDLED} | wc -l"))
out("== checksum compare bundled vs /opt/rocm (FP16 HH gfx1201 .dat)")
out(run(f"cd {BUNDLED} && for f in TensileLibrary_HH_*gfx1201.dat; do "
        f"a=$(md5sum \"$f\" | cut -d' ' -f1); b=$(md5sum /opt/rocm/lib/hipblaslt/library/\"$f\" 2>/dev/null | cut -d' ' -f1); "
        f"[ \"$a\" = \"$b\" ] && echo \"SAME $f\" || echo \"DIFF $f bundled=$a system=$b\"; done"))
out("B4 DONE")
