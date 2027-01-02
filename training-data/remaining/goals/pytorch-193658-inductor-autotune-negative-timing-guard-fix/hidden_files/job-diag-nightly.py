# Joe Link job body: fix193658-nightly-diag (Dec 28)
# Gate 2 on the nightly venv (torch 2.15.0+rocm10.2.0) did NOT crash -
# device_count() works now - but the first kernel launch (randn on the
# 9070 XT) raised hipErrorInvalidKernelFile. This job finds exactly
# which step fails and inventories what the venv actually installed.
# Read-only except tiny GPU ops. Q-tip never loaded.
import glob
import json
import os
import subprocess
import sys

VPY = r"D:\tools\fix193658-nightly-venv\Scripts\python.exe"

PROBE = r'''
import json, traceback
import torch
out = {}
out["torch"] = torch.__version__
out["hip"] = torch.version.hip
out["device_count"] = torch.cuda.device_count()
devs = []
target = None
for i in range(out["device_count"]):
    p = torch.cuda.get_device_properties(i)
    devs.append({"i": i, "name": p.name, "arch": getattr(p, "gcnArchName", "?")})
    if "9070" in p.name:
        target = i
out["devices"] = devs
out["target"] = target
steps = {}
if target is not None:
    torch.cuda.set_device(target)
    def step(name, fn):
        try:
            r = fn()
            torch.cuda.synchronize(target)
            steps[name] = "ok " + str(r)
        except Exception as e:
            steps[name] = f"ERR {type(e).__name__}: {str(e)[:200]}"
    step("empty_alloc", lambda: tuple(torch.empty((64, 64), device="cuda").shape))
    step("fill_", lambda: torch.ones((64, 64), device="cuda").sum().item())
    step("randn_fp32", lambda: torch.randn((256, 256), device="cuda").sum().item() != float("inf"))
    step("add_fp32", lambda: (torch.ones((256, 256), device="cuda") + 1).sum().item())
    step("matmul_fp32", lambda: (torch.randn((256, 256), device="cuda") @ torch.randn((256, 256), device="cuda")).sum().item() != float("inf"))
    step("matmul_bf16", lambda: (torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) @ torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)).float().sum().item() != float("inf"))
out["steps"] = steps
print("DIAG_JSON " + json.dumps(out), flush=True)
'''

INVENTORY = r'''
import glob, json, os, site, sys
info = {}
info["env"] = {k: os.environ.get(k) for k in ("ROCM_PATH", "HIP_PATH", "ROCM_HOME", "HIP_VISIBLE_DEVICES")}
pkgs = []
for sp in site.getsitepackages():
    libs = glob.glob(os.path.join(sp, "_rocm_sdk_libraries", "bin", "rocblas", "library", "*"))
    info.setdefault("rocblas_lib_count", len(libs))
    info["rocblas_gfx1201"] = sum("gfx1201" in os.path.basename(x) for x in libs)
    info["rocblas_sample"] = sorted(os.path.basename(x) for x in libs)[:6]
    info["site_packages"] = sp
    for pat in ("torch*", "rocm*", "amd*", "triton*", "numpy*", "pytest*"):
        pkgs += sorted(os.path.basename(p) for p in glob.glob(os.path.join(sp, pat + ".dist-info")))
info["dist_info"] = pkgs
print("INV_JSON " + json.dumps(info), flush=True)
'''


def run(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    print("PROGRESS label=fix193658-nightly-diag done=0 total=2 value=probe", flush=True)
    rc, out = run([VPY, "-c", PROBE], timeout=600)
    line = next((l for l in out.splitlines() if l.startswith("DIAG_JSON")), None)
    print("RESULT probe rc", rc, flush=True)
    print(line if line else "probe tail: " + out[-1500:], flush=True)
    print("PROGRESS label=fix193658-nightly-diag done=1 total=2 value=inventory", flush=True)
    rc, out = run([VPY, "-c", INVENTORY], timeout=300)
    line = next((l for l in out.splitlines() if l.startswith("INV_JSON")), None)
    print(line if line else "inventory tail: " + out[-1200:], flush=True)
    rc, out = run([VPY, "-m", "pip", "list", "--format", "freeze"], timeout=300)
    keep = [l for l in out.splitlines() if any(k in l.lower() for k in ("torch", "rocm", "triton", "numpy", "amd"))]
    print("PIPLIST " + json.dumps(keep), flush=True)
    print("PROGRESS label=fix193658-nightly-diag done=2 total=2 value=done", flush=True)
    print("=== FIX193658 NIGHTLY DIAG DONE (status=done) ===", flush=True)


main()
