import subprocess, os

os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print(sh("ls -t ~/joe-link/jobs/ | grep -iE 'precompute|convert' | head -6"))
print("=== precompute v3 job.py ===")
print(sh("cat ~/joe-link/jobs/20261212-212124-*/job.py 2>/dev/null | head -120"))
