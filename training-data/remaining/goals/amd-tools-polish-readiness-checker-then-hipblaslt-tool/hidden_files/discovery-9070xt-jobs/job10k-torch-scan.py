#!/usr/bin/env python3
"""iGPU torch-route identification: for each candidate venv, in a
subprocess, import torch, check ROCm availability, and run a small
fp32 matmul on the iGPU (HIP_VISIBLE_DEVICES=2 + HSA override 10.3.0)
verified against numpy. This is a measurement-route probe on the iGPU
- it writes activity.json as the device under measurement."""
import json, os, subprocess, time

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

ACT = "~/joe-link/activity.json"
def activity(working_on, state, progress=None):
    d = {"device": "iGPU (gfx1036)", "working_on": working_on,
         "started": time.strftime("%I:%M %p"), "state": state}
    if progress: d["progress"] = progress
    try:
        with open(ACT, "w") as f: json.dump(d, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

SNIP = r"""
import torch, numpy as np, time, sys
print("torch", torch.__version__, "hip", torch.version.hip, "avail", torch.cuda.is_available(), "ndev", torch.cuda.device_count())
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    sys.exit(3)
print("dev0", torch.cuda.get_device_name(0))
np.random.seed(7)
a = np.random.rand(512, 512).astype(np.float32); b = np.random.rand(512, 512).astype(np.float32)
ref = a @ b
ta = torch.from_numpy(a).cuda(); tb = torch.from_numpy(b).cuda()
tc = ta @ tb; torch.cuda.synchronize()
err = float(np.max(np.abs(tc.cpu().numpy() - ref)))
t0 = time.perf_counter()
for _ in range(5): tc = ta @ tb
torch.cuda.synchronize()
print(f"matmul maxerr={err:.3e} 512^3 x5 in {time.perf_counter()-t0:.2f}s")
"""
VENVS = ["gpu-venv", "venv-torch62", "venv-torch57", "torch1201-venv", "tensile-venv", "venv-torch-build"]
activity("identifying the working torch route for the iGPU carriers", "running", progress="step 1 of 1 - venv scan")
for v in VENVS:
    py = f"~/{v}/bin/python"
    if not os.path.exists(py):
        hb(f"{v}: no python at {py}"); continue
    env = dict(os.environ)
    env.update({"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
    try:
        r = subprocess.run([py, "-c", SNIP], capture_output=True, text=True, env=env, timeout=240)
        out = (r.stdout + r.stderr).strip().replace("\n", " | ")[-500:]
        hb(f"{v}: rc={r.returncode} :: {out}")
    except subprocess.TimeoutExpired:
        hb(f"{v}: TIMEOUT after 240 s")
    except Exception as e:
        hb(f"{v}: {type(e).__name__}: {e}")
activity("torch route scan complete", "done", progress="step 1 of 1 - venv scan")
hb("TORCH SCAN DONE")
