import subprocess
def run(cmd, timeout=1300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
BD = "~/rocblas-gfx1310-probe-build"
run(f"rm -rf {BD} && mkdir -p {BD}", timeout=60)
cfg = (f"cd {BD} && timeout 1100 cmake "
       f"-S ~/src/rocm-libraries/projects/rocblas -B {BD} "
       f"-DCMAKE_CXX_COMPILER=/opt/rocm-7.2.4/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm-7.2.4/bin/amdclang "
       f"-DCMAKE_PREFIX_PATH=/opt/rocm-7.2.4 -DGPU_TARGETS=gfx1310 -DCMAKE_BUILD_TYPE=Release "
       f"> {BD}/configure.log 2>&1; echo CONFIGURE_RC=$?")
rc, out = run(cfg)
print(out[-200:], flush=True)
rc, key = run(f"grep -aiE 'error|gfx1310|unknown|not supported|no such|invalid' {BD}/configure.log | head -14")
print("CONFIGURE_KEY_LINES:\n" + (key if key else "(none)"), flush=True)
rc, tail = run(f"tail -8 {BD}/configure.log")
print("CONFIGURE_TAIL:\n" + tail[:800], flush=True)
print("DONE_GFX1310_CFG", flush=True)
