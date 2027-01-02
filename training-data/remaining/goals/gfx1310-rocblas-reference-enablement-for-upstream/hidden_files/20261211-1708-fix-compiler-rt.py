import subprocess, time
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
LBD = "~/src/llvm-staging-build"
CM = "~/tools/cmake-3.31.6-linux-x86_64/bin/cmake"
rc, out = run(f"cd {LBD} && timeout 600 {CM} . -DLLVM_ENABLE_PROJECTS='clang;lld;compiler-rt' > {LBD}/reconfigure.log 2>&1; echo RC=$?; tail -2 {LBD}/reconfigure.log", timeout=700)
print("LLVM_RECFG: " + out[-250:], flush=True)
def build_heartbeat(bdir, logname, cap):
    proc = subprocess.Popen(f"cd {bdir} && nohup ninja install > {bdir}/{logname} 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
    pid = proc.communicate()[0].strip()
    t0 = time.time(); last = ""
    while time.time() - t0 < cap:
        alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")[1]
        line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {bdir}/{logname} | tail -1")[1][:100]
        if line and line != last:
            print("PROGRESS: " + line, flush=True); last = line
        if alive == "no": break
        time.sleep(45)
    return run(f"tail -2 {bdir}/{logname}")[1][:250]
print("LLVM_INSTALL:\n" + build_heartbeat(LBD, "install2.log", 2400), flush=True)
rc, chk = run("find ~/llvm-staging-install -name 'libclang_rt.builtins.a' | head -2")
print("BUILTINS_A: " + (chk if chk else "(STILL MISSING)"), flush=True)
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
proc = subprocess.Popen(f"cd {BD} && export PATH={ROOT}/bin:$PATH && nohup ninja -j 20 > {BD}/build2.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
print("ROCBLAS_NINJA_PID: " + pid, flush=True)
t0 = time.time(); last = ""
while time.time() - t0 < 3600:
    alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")[1]
    line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {BD}/build2.log | tail -1")[1][:100]
    if line and line != last:
        print("PROGRESS: " + line, flush=True); last = line
    if alive == "no": break
    time.sleep(45)
err = run(f"grep -aiE 'error:|FAILED:' {BD}/build2.log | tail -3")[1][:300]
if err: print("ROCBLAS_ERRORS:\n" + err, flush=True)
print("ROCBLAS_TAIL:\n" + run(f"tail -3 {BD}/build2.log")[1][:400], flush=True)
print("DONE_FIX_CRT", flush=True)
