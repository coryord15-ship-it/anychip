import subprocess

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== setup5700e job.py ===")
print(sh("cat ~/joe-link/jobs/20261212-221130-20261212-2214-auth-setup5700e/job.py"))
print("=== END setup5700e ===")
