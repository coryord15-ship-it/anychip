import subprocess, time
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
env = f"export PATH={ROOT}/bin:$PATH; export ROCM_PATH={ROOT}; export ROCM_VERSION=7.2.53211; "
proc = subprocess.Popen(f"cd {BD} && {env} nohup ninja -j 20 > {BD}/build5.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
print("NINJA_PID: " + pid, flush=True)
t0 = time.time(); last = ""
while time.time() - t0 < 6500:
    alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")
    line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {BD}/build5.log | tail -1")[:110]
    if line and line != last:
        print("PROGRESS: " + line, flush=True); last = line
    if alive == "no": break
    time.sleep(45)
err = run(f"grep -aiE 'error:|FAILED:' {BD}/build5.log | tail -3")[:350]
if err: print("BUILD_ERRORS:\n" + err, flush=True)
print("BUILD_TAIL:\n" + run(f"tail -4 {BD}/build5.log")[:600], flush=True)
print("DONE_ROCBLAS_BUILD3", flush=True)
