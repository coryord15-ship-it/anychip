import subprocess

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== cpu-small driver job.py ===")
print(sh("cat ~/joe-link/jobs/20261212-221719-20261212-2220-auth-cpu-small/job.py"))
