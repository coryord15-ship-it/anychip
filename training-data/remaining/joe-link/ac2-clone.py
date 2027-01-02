import subprocess

SHA = "280627fcd78760214574cec2175456fb2f764347"

def run(cmd, timeout=600):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    print(out, flush=True)
    print(f"[exit {r.returncode}]", flush=True)
    return r.returncode, out

rc, _ = run("git clone git@github.com:coryord15-ship-it/anychip.git ~/anychip-run2")
if rc != 0:
    print("CLONE FAILED — STOP", flush=True)
    raise SystemExit(1)
run(f"cd ~/anychip-run2 && git checkout --detach {SHA}")
rc, out = run("cd ~/anychip-run2 && git rev-parse HEAD")
head = out.strip().splitlines()[0].strip() if out.strip() else ""
print(f"HEAD={head}", flush=True)
print(f"EXPECTED={SHA}", flush=True)
if head == SHA:
    print("HEAD MATCHES PIN", flush=True)
else:
    print("HEAD MISMATCH — STOP", flush=True)
    raise SystemExit(2)
run("cd ~/anychip-run2 && git log --oneline -1 && git status --porcelain | head -5; true")
print("CLONE JOB DONE", flush=True)
