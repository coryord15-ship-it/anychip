import os, subprocess, time
def hb(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
hb("zb-smoke2 start (torch smokes only, tracebacks last)")
DEST = os.path.expanduser("~/fp8-2000-run-zb")
VENV = os.path.expanduser("~/torch211-venv/bin/python")
def run(args, cwd, label, timeout=420):
    hb(f"RUN {label}")
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except Exception as e:
        out, err, rc = "", repr(e), -99
    hb(f"DONE {label} rc={rc}")
    return label, rc, out, err
res = [run([VENV, "smoke_fq_pc.py"], os.path.join(DEST, "c2_fakequant"), "C2"),
       run([VENV, "smoke_vehicles_pc.py"], os.path.join(DEST, "c4_vehicles"), "C4C5C3")]
for label, rc, out, err in res:
    print(f"===== {label} rc={rc} STDOUT tail =====", flush=True)
    print(out[-1200:], flush=True)
    print(f"===== {label} STDERR tail =====", flush=True)
    print(err[-1800:], flush=True)
hb("zb-smoke2 end")
