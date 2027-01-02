import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage5-server.log"
rc, out = run(f"grep -a 'buffer size' {LOG} | head -10")
print("BUFFER_LINES:\n" + out[:1200], flush=True)
rc, out = run(f"grep -aE 'offloaded|model size|n_ctx|MGRDBG' {LOG} | head -8")
print("OTHER:\n" + out[:800], flush=True)
rc, out = run("free -m | head -2")
print("RAM_NOW: " + out.replace("\n"," | "), flush=True)
print("DONE_PROOF", flush=True)
