import subprocess, os

os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== convert-v2 job.py ===")
print(sh("cat ~/joe-link/jobs/20261212-213704-20261212-2140-auth-convert-v2/job.py"))
