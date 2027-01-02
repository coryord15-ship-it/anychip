import subprocess, os

d = os.path.expanduser("~/anychip-live")
ac = os.path.join(d, ".venv", "bin", "anychip")

for dev in ["gfx1201", "adapter:rocm:rocm:0:gfx1201"]:
    r = subprocess.run([ac, "chip", "init", "--device", dev],
                       cwd=d, capture_output=True, text=True, timeout=300)
    print(f"chip init --device {dev} -> exit {r.returncode}", flush=True)
    for line in (r.stdout + r.stderr).strip().splitlines()[:15]:
        print("  ", line, flush=True)
    if r.returncode == 0:
        break

r = subprocess.run([ac, "validate", "chips/amd/gfx1201"],
                   cwd=d, capture_output=True, text=True, timeout=300)
print("validate chips/amd/gfx1201 -> exit", r.returncode, flush=True)
for line in (r.stdout + r.stderr).strip().splitlines()[:10]:
    print("  ", line, flush=True)
print("done", flush=True)
