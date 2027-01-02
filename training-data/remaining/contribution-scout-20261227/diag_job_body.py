# Joe Link job body: issue2-bench-diag
# The staged bench (20261228-032239) installed the stock stack fine and
# inventoried 110/110 gfx1010 files, but the bench died at the first GPU
# tensor: torch.AcceleratorError "invalid kernel file" on gfx1010.
# This diagnostic finds out why, in the SAME isolated venv, without
# changing the bench method:
#  1. what ROCm/HIP env the agent session hands the job
#  2. torch arch list + a tiny fp16 matmul, run three ways:
#     A. absolute venv python (exactly how the bench job ran it)
#     B. venv python with the venv's SDK bin dirs prepended to PATH
#        and ROCM_HOME pointed at the venv SDK (how an activated
#        venv / normal user run resolves the stack)
#     C. B + HSA_OVERRIDE_GFX_VERSION=10.1.0 (diagnostic only - the
#        visitor needed no override; if only C works, that IS the
#        finding)
#  3. tail of the install log for post-install notes
import json, os, subprocess, sys

VENV = r"D:\tools\issue2-stock-venv"
VPY = os.path.join(VENV, "Scripts", "python.exe")
LOG = r"D:\tools\issue2-install.log"

PROBE = r'''
import json, sys, torch
print("ARCH_LIST", json.dumps(torch.cuda.get_arch_list()))
print("HIP", torch.version.hip, "TORCH", torch.__version__)
idx = None
for i in range(torch.cuda.device_count()):
    if "5700" in torch.cuda.get_device_name(i):
        idx = i
props = torch.cuda.get_device_properties(idx)
print("TARGET", idx, torch.cuda.get_device_name(idx), getattr(props, "gcnArchName", "?"))
torch.cuda.set_device(idx)
try:
    a = torch.randn(256, 256, dtype=torch.float16, device="cuda")
    b = torch.randn(256, 256, dtype=torch.float16, device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    print("PROBE_OK fp16 256 checksum", float(c.float().sum().item()))
except Exception as e:
    print("PROBE_FAIL", type(e).__name__, str(e)[:200])
'''


def run(cmd, timeout=300, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip()[-2500:], flush=True)
    return r.returncode


def main():
    print("PROGRESS label=issue2-diag done=0 total=4 value=env", flush=True)
    keys = [k for k in sorted(os.environ) if any(s in k for s in ("ROCM", "HIP", "HSA", "PYTORCH"))]
    print("AGENT_ENV", json.dumps({k: os.environ[k] for k in keys}))
    print("PATH_HEAD", os.environ.get("PATH", "")[:400])

    probe_path = r"D:\tools\issue2-probe.py"
    with open(probe_path, "w", encoding="utf-8") as f:
        f.write(PROBE)

    print("PROGRESS label=issue2-diag done=1 total=4 value=armA-absolute", flush=True)
    print("=== ARM A: absolute venv python, inherited env ===")
    run([VPY, probe_path])

    print("PROGRESS label=issue2-diag done=2 total=4 value=armB-sdk-path", flush=True)
    print("=== ARM B: venv SDK on PATH + ROCM_HOME ===")
    import glob, site
    sdk_dirs = []
    for sp in site.getsitepackages():
        sdk_dirs += glob.glob(os.path.join(sp, "_rocm_sdk_core", "bin"))
        sdk_dirs += glob.glob(os.path.join(sp, "_rocm_sdk_libraries", "bin"))
    envB = dict(os.environ)
    envB["PATH"] = os.path.join(VENV, "Scripts") + ";" + ";".join(sdk_dirs) + ";" + envB.get("PATH", "")
    core = [d for d in sdk_dirs if "_rocm_sdk_core" in d]
    if core:
        envB["ROCM_HOME"] = os.path.dirname(core[0])
    print("SDK_DIRS", json.dumps(sdk_dirs))
    print("ROCM_HOME_B", envB.get("ROCM_HOME"))
    run([VPY, probe_path], env=envB)

    print("PROGRESS label=issue2-diag done=3 total=4 value=armC-override", flush=True)
    print("=== ARM C: B + HSA_OVERRIDE_GFX_VERSION=10.1.0 (diagnostic only) ===")
    envC = dict(envB)
    envC["HSA_OVERRIDE_GFX_VERSION"] = "10.1.0"
    run([VPY, probe_path], env=envC)

    print("PROGRESS label=issue2-diag done=4 total=4 value=install-log", flush=True)
    if os.path.exists(LOG):
        with open(LOG, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        print("INSTALL_LOG_TAIL")
        print("\n".join(lines[-25:]))
    print("=== ISSUE2 DIAG DONE (status=done) ===")


main()
