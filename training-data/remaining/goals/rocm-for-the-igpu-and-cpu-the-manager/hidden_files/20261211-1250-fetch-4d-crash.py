import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage4d-server.log"
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'assert|error|fail|abort|reserve|split|buffer' | tail -14")
print("KEY_LINES:\n" + out[:1700], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -8")
print("RAW_TAIL:\n" + out[:1100], flush=True)
print("DONE_FETCH4D", flush=True)
