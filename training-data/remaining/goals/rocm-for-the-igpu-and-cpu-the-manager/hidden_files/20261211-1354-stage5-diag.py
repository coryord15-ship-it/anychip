import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage5-server.log"
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'error|fail|alloc|abort|assert|MGRDBG|not supported|invalid' | head -20")
print("ERRLINES:\n" + out[:1600], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -18")
print("TAIL:\n" + out[:1600], flush=True)
print("DONE_DIAG", flush=True)
