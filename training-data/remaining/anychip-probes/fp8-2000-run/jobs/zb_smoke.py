import base64, io, os, subprocess, sys, tarfile, time
def hb(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
hb("zb-smoke start")
DEST = os.path.expanduser("~/fp8-2000-run-zb")
os.makedirs(DEST, exist_ok=True)
raw = base64.b64decode("""TRAINING_PAYLOAD payloads/544bb3d3c0fed022.b64.txt""")
tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(DEST)
hb(f"extracted to {DEST}")
VENV = os.path.expanduser("~/torch211-venv/bin/python")
def run(args, cwd, label, timeout=600):
    hb(f"RUN {label}")
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        print(p.stdout[-3000:], flush=True)
        if p.returncode != 0:
            print("STDERR:", p.stderr[-1500:], flush=True)
        rc = p.returncode
    except Exception as e:
        print("EXC:", repr(e), flush=True); rc = -99
    hb(f"DONE {label} rc={rc}")
    return rc
rc1 = run([VENV, "smoke_fq_pc.py"], os.path.join(DEST, "c2_fakequant"), "C2 torch smoke")
rc2 = run([VENV, "smoke_vehicles_pc.py"], os.path.join(DEST, "c4_vehicles"), "C4/C5/C3 smoke")
rc3 = run(["bash", "-c", "bash build.sh && ./vk_host 0"], os.path.join(DEST, "c1_vulkan"), "C1 vulkan dev0", timeout=300)
run(["bash", "premise_check.sh"], os.path.join(DEST, "c1_vulkan"), "C1 premise check", timeout=120)
hb(f"zb-smoke end rc: C2={rc1} C4={rc2} C1={rc3}")
