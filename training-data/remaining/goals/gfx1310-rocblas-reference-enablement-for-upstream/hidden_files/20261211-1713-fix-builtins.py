import subprocess, time
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
LBD = "~/src/llvm-staging-build"
def ninja_bg(bdir, args, logname):
    proc = subprocess.Popen(f"cd {bdir} && nohup ninja {args} > {bdir}/{logname} 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
    return proc.communicate()[0].strip()
def wait_pid(pid, bdir, logname, cap):
    t0 = time.time(); last = ""
    while time.time() - t0 < cap:
        alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")[1]
        line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {bdir}/{logname} | tail -1")[1][:100]
        if line and line != last:
            print("PROGRESS: " + line, flush=True); last = line
        if alive == "no": break
        time.sleep(40)
    return run(f"tail -2 {bdir}/{logname}")[1][:250]
pid = ninja_bg(LBD, "clang_rt.builtins-x86_64 -j 20", "builtins.log")
print("BUILTINS_BUILD:\n" + wait_pid(pid, LBD, "builtins.log", 1500), flush=True)
rc, a = run(f"find {LBD} -name 'libclang_rt.builtins*.a' | head -3")
print("FOUND_A:\n" + a, flush=True)
if a:
    src = a.split("\n")[0].strip()
    dst = "~/llvm-staging-install/lib/clang/24/lib/x86_64-unknown-linux-gnu/libclang_rt.builtins.a"
    rc, cp = run(f"mkdir -p $(dirname {dst}) && cp {src} {dst} && ls -la {dst}")
    print("INSTALLED_A: " + cp[-200:], flush=True)
open("/tmp/t.cpp", "w").write("int main(){return 0;}\n")
rc, out = run("~/rocm-staging-root/bin/amdclang++ /tmp/t.cpp -o /tmp/t.out")
print(f"HOST_LINK_TEST rc={rc} :: " + out[-150:], flush=True)
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
pid = ninja_bg(BD, "-j 20", "build3.log")
run(f"sed -i 's|nohup ninja |export PATH={ROOT}/bin:$PATH; nohup ninja |' /dev/null", timeout=10)
print("ROCBLAS_PID: " + pid, flush=True)
t0 = time.time(); last = ""
while time.time() - t0 < 4200:
    alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")[1]
    line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {BD}/build3.log | tail -1")[1][:100]
    if line and line != last:
        print("PROGRESS: " + line, flush=True); last = line
    if alive == "no": break
    time.sleep(45)
err = run(f"grep -aiE 'error:|FAILED:' {BD}/build3.log | tail -3")[1][:300]
if err: print("ROCBLAS_ERRORS:\n" + err, flush=True)
print("ROCBLAS_TAIL:\n" + run(f"tail -3 {BD}/build3.log")[1][:400], flush=True)
print("DONE_FIX_BUILTINS", flush=True)
