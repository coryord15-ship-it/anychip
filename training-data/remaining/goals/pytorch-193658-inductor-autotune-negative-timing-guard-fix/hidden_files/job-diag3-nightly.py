# Joe Link job body: fix193658-nightly-diag3 (Dec 28)
# After amd-torch-device-gfx1201 landed, the failure changed from
# hipErrorInvalidKernelFile to hipErrorOutOfMemory on every launch,
# even a 16 KB fill_. This probe checks whether VRAM is genuinely full,
# whether the OOM is arch-specific (contrast: 5700 XT in the same
# process), and whether isolating the 9070 via HIP_VISIBLE_DEVICES
# changes anything. Read-only except tiny GPU ops. Q-tip never loaded.
import json
import subprocess

VPY = r"D:\tools\fix193658-nightly-venv\Scripts\python.exe"

PROBE = r'''
import json, os
import torch
out = {"torch_file": torch.__file__}
n = torch.cuda.device_count()
out["device_count"] = n
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    try:
        free, total = torch.cuda.mem_get_info(i)
        mem = {"free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}
    except Exception as e:
        mem = {"mem_err": str(e)[:120]}
    out[f"dev{i}"] = {"name": p.name, "arch": getattr(p, "gcnArchName", "?"), **mem}
def trial(dev, label):
    try:
        torch.cuda.set_device(dev)
        x = torch.ones((64, 64), device=f"cuda:{dev}")
        torch.cuda.synchronize(dev)
        return label + " ok " + str(float(x.sum().item()))
    except Exception as e:
        return label + f" ERR {type(e).__name__}: {str(e)[:140]}"
out["trial_9070"] = trial(1, "fill_9070")
out["trial_5700"] = trial(0, "fill_5700")
print("DIAG3_JSON " + json.dumps(out), flush=True)
'''

PROBE_ISO = r'''
import json
import torch
out = {"visible_count": torch.cuda.device_count()}
if out["visible_count"]:
    p = torch.cuda.get_device_properties(0)
    out["dev0"] = {"name": p.name, "arch": getattr(p, "gcnArchName", "?")}
    try:
        free, total = torch.cuda.mem_get_info(0)
        out["mem"] = {"free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}
        x = torch.ones((64, 64), device="cuda:0")
        torch.cuda.synchronize(0)
        out["fill_iso"] = "ok " + str(float(x.sum().item()))
    except Exception as e:
        out["fill_iso"] = f"ERR {type(e).__name__}: {str(e)[:160]}"
print("ISO_JSON " + json.dumps(out), flush=True)
'''


def run(cmd, timeout=600, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    print("PROGRESS label=fix193658-nightly-diag3 done=0 total=3 value=probe", flush=True)
    rc, out = run([VPY, "-c", PROBE], timeout=600)
    line = next((l for l in out.splitlines() if l.startswith("DIAG3_JSON")), None)
    print(line if line else "probe tail: " + out[-1200:], flush=True)
    print("PROGRESS label=fix193658-nightly-diag3 done=1 total=3 value=isolated", flush=True)
    import os
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "1"
    rc, out = run([VPY, "-c", PROBE_ISO], timeout=600, env=env)
    line = next((l for l in out.splitlines() if l.startswith("ISO_JSON")), None)
    print(line if line else "iso tail: " + out[-1200:], flush=True)
    print("PROGRESS label=fix193658-nightly-diag3 done=2 total=3 value=piplist", flush=True)
    rc, out = run([VPY, "-m", "pip", "list", "--format", "freeze"], timeout=300)
    keep = [l for l in out.splitlines() if any(k in l.lower() for k in ("torch", "rocm", "triton", "amd"))]
    print("PIPLIST " + json.dumps(keep), flush=True)
    print("PROGRESS label=fix193658-nightly-diag3 done=3 total=3 value=done", flush=True)
    print("=== FIX193658 NIGHTLY DIAG3 DONE (status=done) ===", flush=True)


main()
