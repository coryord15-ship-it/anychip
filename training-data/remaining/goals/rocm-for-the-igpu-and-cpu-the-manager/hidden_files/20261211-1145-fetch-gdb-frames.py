import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
rc, out = run("grep -a -A3 -B3 'runContractionProblem' ~/joe-link/gap-probe/mgr-gdb.log | grep -av TensileLibrary | head -40")
print("CALLER_FRAMES:\n" + out[:2400], flush=True)
rc, out = run("grep -a 'Thread .* received signal' ~/joe-link/gap-probe/mgr-gdb.log | head -3")
print("SIGNAL_LINE: " + out, flush=True)
print("DONE_FETCH", flush=True)
