import subprocess, os, time
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage6-server.log"
rc, pid = run("pgrep -f '[l]lama-server' | head -1")
print("SERVER_PID: " + pid, flush=True)
rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
print("HEALTH: " + h[:160], flush=True)
for i in range(2):
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
    _, fr = run("free -m | sed -n 2p")
    vv = " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l)
    print(f"SAMPLE{i} vram[{vv}] ram[{fr.strip()[:60]}]", flush=True)
    if i == 0: time.sleep(20)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -12")
print("LOG_TAIL:\n" + out[:1400], flush=True)
if pid.strip().isdigit():
    rc, bt = run(f"sudo -n gdb -p {pid.strip()} -batch -ex 'set pagination off' -ex 'thread apply all bt 10' 2>/dev/null | grep -aE '^Thread|#[0-9]+ ' | head -60", timeout=240)
    print("BACKTRACE:\n" + bt[:2200], flush=True)
print("DONE_STAGE6_DIAG", flush=True)
