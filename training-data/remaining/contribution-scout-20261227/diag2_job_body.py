# Joe Link job body: issue2-bench-diag2
# Diag1 (20261228-032642) showed "invalid kernel file" on gfx1010 in all
# three arms - but its arm B computed SDK paths from the JOB process's
# site-packages (the agent's base Python 3.12), not the venv's, so the
# venv-SDK arm was never actually tested. This job:
#  1. inventories the venv itself (pip list rocm/torch; hsaco files in
#     the venv's torch tree, by arch)
#  2. ARM B2: probe with SDK bin dirs computed FROM THE VENV python,
#     ROCM_HOME = the venv's _rocm_sdk_core (activated-venv equivalent)
#  3. ARM F: same tiny probe on the 9070 XT (gfx1201), plain env -
#     decisive split: if gfx1201 runs and gfx1010 never does, the
#     stable wheel's torch kernels don't run on gfx1010 on this box
#  4. ARM G: gfx1010 probe with HIP_VISIBLE_DEVICES=0 (5700 XT only)
import glob, json, os, subprocess, sys

VENV = r"D:\tools\issue2-stock-venv"
VPY = os.path.join(VENV, "Scripts", "python.exe")

PROBE = r'''
import json, sys, torch
want = sys.argv[1]
print("ARCH_LIST_HAS_GFX1010", "gfx1010" in torch.cuda.get_arch_list())
idx = None
for i in range(torch.cuda.device_count()):
    if want in torch.cuda.get_device_name(i):
        idx = i
if idx is None:
    print("PROBE_NODEVICE", want)
    sys.exit(0)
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
    print("PROBE_FAIL", type(e).__name__, str(e)[:160])
'''

INV = r'''
import glob, json, os, site, subprocess, sys
print("VENV_SITE", json.dumps(site.getsitepackages()))
r = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True)
keep = [l for l in r.stdout.splitlines() if any(k in l.lower() for k in ("rocm", "torch", "numpy", "triton"))]
print("PIP_LIST")
print("\n".join(keep))
hs = []
for sp in site.getsitepackages():
    hs += glob.glob(os.path.join(sp, "torch", "**", "*.hsaco"), recursive=True)
    hs += glob.glob(os.path.join(sp, "torch", "lib", "*"))
print("TORCH_HSACO_COUNT", len([h for h in hs if h.endswith(".hsaco")]))
print("TORCH_HSACO_GFX1010", len([h for h in hs if "gfx1010" in h]))
sdk = []
for sp in site.getsitepackages():
    sdk += glob.glob(os.path.join(sp, "_rocm_sdk_core", "bin"))
    sdk += glob.glob(os.path.join(sp, "_rocm_sdk_libraries", "bin"))
print("VENV_SDK_DIRS", json.dumps(sdk))
'''


def run(cmd, timeout=300, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        out = (r.stdout or "") + (r.stderr or "")
        print(out.strip()[-2200:], flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print("RUN_TIMEOUT", timeout, flush=True)
        return -9, ""


def main():
    print("PROGRESS label=issue2-diag2 done=0 total=4 value=venv-inventory", flush=True)
    rc, out = run([VPY, "-c", INV], timeout=300)
    sdk_dirs = []
    for line in out.splitlines():
        if line.startswith("VENV_SDK_DIRS"):
            try:
                sdk_dirs = json.loads(line.split(" ", 1)[1])
            except Exception:
                pass

    probe_path = r"D:\tools\issue2-probe2.py"
    with open(probe_path, "w", encoding="utf-8") as f:
        f.write(PROBE)

    print("PROGRESS label=issue2-diag2 done=1 total=4 value=armB2-venv-sdk", flush=True)
    print("=== ARM B2: venv-computed SDK PATH + ROCM_HOME, gfx1010 ===")
    envB = dict(os.environ)
    envB["PATH"] = os.path.join(VENV, "Scripts") + ";" + ";".join(sdk_dirs) + ";" + envB.get("PATH", "")
    core = [d for d in sdk_dirs if "_rocm_sdk_core" in d]
    if core:
        envB["ROCM_HOME"] = os.path.dirname(core[0])
    print("ROCM_HOME_B2", envB.get("ROCM_HOME"))
    run([VPY, probe_path, "5700"], env=envB)

    print("PROGRESS label=issue2-diag2 done=2 total=4 value=armF-gfx1201", flush=True)
    print("=== ARM F: plain env, gfx1201 (9070 XT) ===")
    run([VPY, probe_path, "9070"])

    print("PROGRESS label=issue2-diag2 done=3 total=4 value=armG-single-device", flush=True)
    print("=== ARM G: HIP_VISIBLE_DEVICES=0, gfx1010 ===")
    envG = dict(os.environ)
    envG["HIP_VISIBLE_DEVICES"] = "0"
    run([VPY, probe_path, "5700"], env=envG)

    print("PROGRESS label=issue2-diag2 done=4 total=4 value=done", flush=True)
    print("=== ISSUE2 DIAG2 DONE (status=done) ===")


main()
