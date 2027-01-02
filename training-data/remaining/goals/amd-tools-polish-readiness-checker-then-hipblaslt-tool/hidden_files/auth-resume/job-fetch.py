import subprocess

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== runner.py ===")
print(sh("cat /mnt/nvme-stage/auth-work/runner.py"))
print("=== recent jobs ===")
print(sh("ls -t ~/joe-link/jobs/ | head -12"))
