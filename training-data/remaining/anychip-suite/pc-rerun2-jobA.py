import subprocess, sys, threading, time, os

SHA = "280627fcd78760214574cec2175456fb2f764347"
HOME = os.path.expanduser("~")
stop_hb = threading.Event()

def hb():
    n = 0
    while not stop_hb.wait(60):
        n += 1
        print(f"[heartbeat {n}] job A alive", flush=True)

threading.Thread(target=hb, daemon=True).start()

def run(label, cmd, cwd=None, tail=None):
    print(f"\n===== {label} =====\n$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    if tail:
        out = "\n".join(out.splitlines()[-tail:])
    print(out, flush=True)
    print(f"[exit {p.returncode}] {label}", flush=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")

d = os.path.join(HOME, "anychip-rerun2")
run("cleanup", f"rm -rf {d}")
rc, _ = run("step1 clone", f"git clone git@github.com:coryord15-ship-it/anychip.git {d}", tail=5)
if rc != 0:
    print("CLONE FAILED — stopping", flush=True); sys.exit(1)
rc, out = run("step2 checkout+verify", f"git checkout --detach {SHA} 2>&1 | tail -2 && git rev-parse HEAD", cwd=d)
if SHA not in out:
    print("HEAD MISMATCH — stopping", flush=True); sys.exit(1)
run("step3 venv", "python3 -m venv .venv", cwd=d)
rc, _ = run("step3 pip install", ". .venv/bin/activate && python3 -m pip install -e .[dev]", cwd=d, tail=4)
if rc != 0:
    print("PIP INSTALL FAILED — stopping", flush=True); sys.exit(1)
run("step4 version", ". .venv/bin/activate && anychip --version", cwd=d)
run("step5 deps check", ". .venv/bin/activate && anychip deps check", cwd=d)
run("step6 deps dry-run", ". .venv/bin/activate && anychip deps install --dry-run", cwd=d)
run("step7 inventory", ". .venv/bin/activate && anychip inventory", cwd=d)
run("step7b inventory json", ". .venv/bin/activate && anychip inventory --json > /tmp/inv.json 2>/tmp/inv.err; echo rc=$?; head -c 1500 /tmp/inv.json; head -c 300 /tmp/inv.err", cwd=d)
stop_hb.set()
print("\nJOB A DONE", flush=True)
