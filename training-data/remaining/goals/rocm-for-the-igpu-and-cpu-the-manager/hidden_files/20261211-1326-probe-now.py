import subprocess, os
def run(cmd, timeout=30):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage4j-server.log"
rc, out = run("pgrep -a -f '[l]lama-server' | head -2")
print("SERVER: " + (out if out else "(none)"), flush=True)
rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
print("VRAM: " + out.replace("\n"," | "), flush=True)
rc, out = run(f"grep -a 'MGRDBG' {LOG} | head -6")
print("MGRDBG: " + (out if out else "(none)"), flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'buffer size|offloaded|pre-allocated|error|listening|ready' | head -10")
print("KEYLOG:\n" + out[:1200], flush=True)
try:
    import urllib.request
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
        print("HEALTH: " + str(r.status), flush=True)
except Exception as e:
    print("HEALTH_ERR: " + str(e)[:90], flush=True)
print("DONE_PROBE", flush=True)
