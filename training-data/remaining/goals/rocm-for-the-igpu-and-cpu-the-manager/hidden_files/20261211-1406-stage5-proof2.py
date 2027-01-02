import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage5-server.log"
rc, out = run(f"wc -l {LOG}")
print("LOGLINES: " + out, flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -a 'ROCm' | head -16")
print("ROCM_LINES:\n" + out[:1500], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'tensor|assign|split' | head -12")
print("TENSOR_LINES:\n" + out[:1300], flush=True)
print("DONE_PROOF2", flush=True)
