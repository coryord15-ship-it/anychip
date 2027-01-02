import base64, io, os, subprocess, tarfile
DEST = os.path.expanduser("~/fp8-2000-run-zb")
raw = base64.b64decode("""TRAINING_PAYLOAD payloads/1e5f700f688080d5.b64.txt""")
tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(DEST)
print("re-extracted with fixes", flush=True)
VENV = os.path.expanduser("~/torch211-venv/bin/python")
for args, cwd, label in [
    ([VENV, "smoke_fq_pc.py"], os.path.join(DEST, "c2_fakequant"), "C2"),
    ([VENV, "smoke_vehicles_pc.py"], os.path.join(DEST, "c4_vehicles"), "C4C5C3")]:
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=420)
    print(f"##### {label} rc={p.returncode}", flush=True)
    print(p.stdout[-1600:], flush=True)
    if p.returncode != 0:
        tail = [l for l in p.stderr.strip().splitlines() if l.strip()]
        print("ERR-LAST:", " || ".join(tail[-3:])[:1200], flush=True)
print("zb-smoke4 end", flush=True)
