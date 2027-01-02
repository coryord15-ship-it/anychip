import subprocess, os

def run(cmd, timeout=120):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    print(out, flush=True)
    print(f"[exit {r.returncode}]", flush=True)
    return r.returncode, out

run("whoami; echo HOME=$HOME; pwd")
run("ls -ld ~/anychip-run2 2>&1; ls -ld ~/anychip-rerun2 2>&1; ls -ld ~/anychip-fresh 2>&1")
run("git --version; python3 --version; which python3")
run("ssh -T -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 git@github.com 2>&1; true", timeout=60)
run("df -h ~ | tail -1; nproc; free -g | head -2")
print("RECON DONE", flush=True)
