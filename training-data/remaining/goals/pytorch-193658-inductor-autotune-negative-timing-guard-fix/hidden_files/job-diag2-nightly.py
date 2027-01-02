# Joe Link job body: fix193658-nightly-diag2 (Dec 28)
# The nightly venv's every kernel launch failed hipErrorInvalidKernelFile.
# The whl-next index carries a per-arch companion wheel the first install
# missed: amd-torch-device-gfx1201 == 2.15.0+rocm10.2.0 (the gfx1010
# sibling's absence likewise explains the issue-#2 lane's identical
# failure). Install it into the isolated venv ONLY, then re-run the
# step probe on the RX 9070 XT. Q-tip never loaded.
import json
import subprocess

VPY = r"D:\tools\fix193658-nightly-venv\Scripts\python.exe"
INDEX = "https://stable.repo.amd.com/rocm/whl-next/"

PROBE = r'''
import json
import torch
out = {}
out["device_count"] = torch.cuda.device_count()
target = None
for i in range(out["device_count"]):
    p = torch.cuda.get_device_properties(i)
    if "9070" in p.name:
        target = i
        out["device"] = {"i": i, "name": p.name, "arch": getattr(p, "gcnArchName", "?")}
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
            steps[name] = f"ERR {type(e).__name__}: {str(e)[:160]}"
    step("fill_", lambda: torch.ones((64, 64), device="cuda").sum().item())
    step("randn_fp32", lambda: float(torch.randn((256, 256), device="cuda").sum().item()))
    step("matmul_fp32", lambda: float((torch.randn((256, 256), device="cuda") @ torch.randn((256, 256), device="cuda")).sum().item()))
    step("matmul_bf16", lambda: float((torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) @ torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)).float().sum().item()))
out["steps"] = steps
print("DIAG2_JSON " + json.dumps(out), flush=True)
'''


def run(cmd, timeout=1200):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    print("PROGRESS label=fix193658-nightly-diag2 done=0 total=2 value=install-device-wheel", flush=True)
    rc, out = run([VPY, "-m", "pip", "install", "-q", "--index-url", INDEX,
                   "--extra-index-url", "https://pypi.org/simple",
                   "amd-torch-device-gfx1201==2.15.0+rocm10.2.0"], timeout=1800)
    print("INSTALL_DEVICE rc", rc, flush=True)
    if rc != 0:
        print("install tail:", out[-1200:], flush=True)
        print("=== FIX193658 NIGHTLY DIAG2 DONE (status=install-failed) ===", flush=True)
        return
    print("PROGRESS label=fix193658-nightly-diag2 done=1 total=2 value=probe", flush=True)
    rc, out = run([VPY, "-c", PROBE], timeout=600)
    line = next((l for l in out.splitlines() if l.startswith("DIAG2_JSON")), None)
    print("RESULT probe rc", rc, flush=True)
    print(line if line else "probe tail: " + out[-1200:], flush=True)
    print("PROGRESS label=fix193658-nightly-diag2 done=2 total=2 value=done", flush=True)
    print("=== FIX193658 NIGHTLY DIAG2 DONE (status=done) ===", flush=True)


main()
