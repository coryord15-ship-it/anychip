import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage5-server.log"
rc, out = run(f"grep -av TensileLibrary {LOG} | head -18")
print("LOG_PART1:\n" + out[:1700], flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | tail -n +19 | head -18")
print("LOG_PART2:\n" + out[:1700], flush=True)
print("DONE_LOGDUMP", flush=True)
