import subprocess, re
BD = "~/src/llvm-staging-build"
try:
    p = subprocess.run(f"cd {BD} && timeout 6800 ninja -j 20 > {BD}/build1.log 2>&1; echo BUILD_RC=$?", shell=True, capture_output=True, text=True, timeout=6950)
    out = (p.stdout+p.stderr).strip()
except subprocess.TimeoutExpired:
    out = "JOB_TIMEOUT"
print(out[-200:], flush=True)
try:
    tail = subprocess.run(f"tail -3 {BD}/build1.log", shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
except Exception as e:
    tail = f"ERR {e}"
print("BUILD_TAIL:\n" + tail[:500], flush=True)
print("DONE_LLVM_BUILD1", flush=True)
