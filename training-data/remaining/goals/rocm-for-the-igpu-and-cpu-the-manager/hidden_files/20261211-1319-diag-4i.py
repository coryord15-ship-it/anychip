import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage4i-server.log"
rc, out = run("pgrep -a -f '[l]lama-server' | head -3")
print("SERVER_PROC: " + (out if out else "(none)"), flush=True)
rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
print("VRAM:\n" + out, flush=True)
rc, out = run("free -m | head -2; uptime")
print("RAM: " + out.replace("\n"," | "), flush=True)
rc, out = run(f"grep -a 'MGRDBG' {LOG} | head -8")
print("MGRDBG:\n" + (out if out else "(none)"), flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -8")
print("SERVER_LOG_TAIL:\n" + out[:1300], flush=True)
rc, out = run("dmesg 2>/dev/null | grep -aiE 'oom|killed process' | tail -4")
print("DMESG_OOM: " + (out if out else "(none/unreadable)"), flush=True)
try:
    import urllib.request, json
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
        print("HEALTH: " + str(r.status), flush=True)
except Exception as e:
    print("HEALTH_ERR: " + str(e)[:100], flush=True)
print("DONE_DIAG4I", flush=True)
