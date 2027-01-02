import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage4j-server.log"
rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
print("VRAM_NOW: " + out.replace("\n"," | "), flush=True)
rc, out = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3")
print("PROCS: " + (out if out else "(none)"), flush=True)
rc, out = run("free -m | head -2")
print("RAM: " + out.replace("\n"," | "), flush=True)
rc, out = run(f"grep -a 'MGRDBG' {LOG} | head -6")
print("MGRDBG_4J: " + (out if out else "(none)"), flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'buffer size|offloaded|pre-allocated|listening|n_ctx|graph' | head -10")
print("KEYLOG_4J:\n" + out[:1200], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -5")
print("LOG_TAIL_4J:\n" + out[:900], flush=True)
print("DONE_POSTFREEZE", flush=True)
