import subprocess, os

d = os.path.expanduser("~/anychip-live")
py = os.path.join(d, ".venv", "bin", "pytest")
print("pytest starting", flush=True)
r = subprocess.run([py, "-q"], cwd=d, capture_output=True, text=True, timeout=3000)
tail = (r.stdout + r.stderr).strip().splitlines()
for line in tail[-12:]:
    print("  ", line, flush=True)
print("pytest exit", r.returncode, flush=True)
print("done", flush=True)
