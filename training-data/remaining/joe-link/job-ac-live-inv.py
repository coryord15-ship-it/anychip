import subprocess, os

d = os.path.expanduser("~/anychip-live")
ac = os.path.join(d, ".venv", "bin", "anychip")

r = subprocess.run([ac, "inventory"], cwd=d, capture_output=True, text=True, timeout=300)
print("inventory exit", r.returncode, flush=True)
lines = (r.stdout + r.stderr).strip().splitlines()
print("lines:", len(lines), flush=True)
for line in lines[:80]:
    print("  ", line, flush=True)

r = subprocess.run([ac, "questions", "stats"], cwd=d, capture_output=True, text=True, timeout=300)
print("questions stats exit", r.returncode, flush=True)
lines = (r.stdout + r.stderr).strip().splitlines()
for line in lines[:30]:
    print("  ", line, flush=True)
print("done", flush=True)
