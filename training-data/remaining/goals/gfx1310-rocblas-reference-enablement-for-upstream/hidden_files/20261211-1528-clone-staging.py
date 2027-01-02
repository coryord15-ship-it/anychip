import subprocess, os
def run(cmd, timeout=1500):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
os.chdir("~/src")
if not os.path.exists("~/src/llvm-project-staging"):
    rc, out = run("git clone --depth 1 --branch amd-staging https://github.com/ROCm/llvm-project.git llvm-project-staging 2>&1 | tail -2", timeout=1500)
    print("LLVM_CLONE rc=" + str(rc) + " " + out[-200:], flush=True)
else:
    print("LLVM_CLONE already present", flush=True)
rc, chk = run("grep -c 'gfx1310' ~/src/llvm-project-staging/llvm/lib/Target/AMDGPU/GCNProcessors.td")
print("STAGING_LLVM_GFX1310_DEFS: " + chk, flush=True)
rc, sz = run("du -sh ~/src/llvm-project-staging | cut -f1")
print("CLONE_SIZE: " + sz, flush=True)
if not os.path.exists("~/src/DeviceLibs-staging"):
    rc, out = run("git clone --depth 1 --branch amd-staging https://github.com/ROCm/DeviceLibs.git DeviceLibs-staging 2>&1 | tail -2", timeout=900)
    print("DEVLIBS_CLONE rc=" + str(rc) + " " + out[-200:], flush=True)
else:
    print("DEVLIBS_CLONE already present", flush=True)
print("DONE_GFX1310_CLONE", flush=True)
