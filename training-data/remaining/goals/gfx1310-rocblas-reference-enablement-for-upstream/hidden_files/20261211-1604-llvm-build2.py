import subprocess, time, os, re
BD = "~/src/llvm-staging-build"
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("NINJA_ALIVE: " + (run("pgrep -a ninja | head -2") or "(none)"), flush=True)
print("LAST_LOG: " + run(f"tail -1 {BD}/build1.log")[:120], flush=True)
proc = subprocess.Popen(f"cd {BD} && nohup ninja -j 20 > {BD}/build2.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
print("NINJA_PID: " + pid, flush=True)
last = ""
t0 = time.time()
while time.time() - t0 < 6600:
    alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")
    line = run(f"grep -aE '^\\[[0-9]+/[0-9]+\\]' {BD}/build2.log | tail -1")[:110]
    if line and line != last:
        print("PROGRESS: " + line, flush=True); last = line
    if alive == "no":
        break
    time.sleep(45)
tail = run(f"tail -4 {BD}/build2.log")
print("BUILD2_TAIL:\n" + tail[:600], flush=True)
done = run(f"grep -acE '^\\[[0-9]+/[0-9]+\\]' {BD}/build2.log")
print("DONE_LLVM_BUILD2", flush=True)
