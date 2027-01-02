import subprocess, os, json

d = os.path.expanduser("~/anychip-live")
ac = os.path.join(d, ".venv", "bin", "anychip")

r = subprocess.run([ac, "--help"], cwd=d, capture_output=True, text=True, timeout=120)
print("top-level help exit", r.returncode, flush=True)
for line in (r.stdout + r.stderr).splitlines():
    if "verif" in line.lower() or "report" in line.lower():
        print("  help:", line.strip(), flush=True)

for sub in (["verify", "--help"], ["report", "--help"]):
    r = subprocess.run([ac] + sub, cwd=d, capture_output=True, text=True, timeout=120)
    print("+", " ".join(sub), "exit", r.returncode, flush=True)
    for line in (r.stdout + r.stderr).splitlines()[:12]:
        print("  ", line.strip(), flush=True)

r = subprocess.run([ac, "report", "gfx1201"], cwd=d, capture_output=True, text=True, timeout=600)
print("report gfx1201 exit", r.returncode, flush=True)
lines = (r.stdout + r.stderr).strip().splitlines()
print("report lines:", len(lines), flush=True)
for line in lines[:40]:
    print("  ", line, flush=True)
for line in lines[-10:]:
    print("  tail:", line, flush=True)
print("done", flush=True)
