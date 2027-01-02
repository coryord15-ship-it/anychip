import os, subprocess
DEST = os.path.expanduser("~/fp8-2000-run-zb")
VENV = os.path.expanduser("~/torch211-venv/bin/python")
for args, cwd, label in [
    ([VENV, "smoke_fq_pc.py"], os.path.join(DEST, "c2_fakequant"), "C2"),
    ([VENV, "smoke_vehicles_pc.py"], os.path.join(DEST, "c4_vehicles"), "C4C5C3")]:
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=420)
    print(f"##### {label} rc={p.returncode}", flush=True)
    print("OUT:", p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "(none)", flush=True)
    tail = [l for l in p.stderr.strip().splitlines() if l.strip()]
    print("ERR-LAST:", " || ".join(tail[-3:])[:1500], flush=True)
print("zb-smoke3 end", flush=True)
