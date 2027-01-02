import subprocess
def sh(cmd, t=180):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return pr.returncode, (pr.stdout + pr.stderr).strip()
print(sh("ls -la ~/wave4/g2/"), flush=True)
print(sh("~/wave4/g2/bw 0; echo rc=$?"), flush=True)
print(sh("~/wave4/g2/bw 1; echo rc=$?"), flush=True)
print(sh("~/wave4/g2/bw 2; echo rc=$?"), flush=True)
print("BWDEBUG_DONE", flush=True)
