import subprocess, time
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
proc = subprocess.Popen(f"cd {BD} && export PATH={ROOT}/bin:$PATH && nohup ninja -j 20 > {BD}/build1.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
print("NINJA_PID: " + pid, flush=True)
t0 = time.time(); last = ""
while time.time() - t0 < 6600:
    alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")
    line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {BD}/build1.log | tail -1")[:110]
    if line and line != last:
        print("PROGRESS: " + line, flush=True); last = line
    err = run(f"grep -aiE 'error:|FAILED:' {BD}/build1.log | tail -2")[:220]
    if alive == "no":
        if err: print("BUILD_ERRORS:\n" + err, flush=True)
        break
    time.sleep(45)
print("BUILD_TAIL:\n" + run(f"tail -4 {BD}/build1.log")[:600], flush=True)
print("DONE_ROCBLAS_BUILD1", flush=True)
