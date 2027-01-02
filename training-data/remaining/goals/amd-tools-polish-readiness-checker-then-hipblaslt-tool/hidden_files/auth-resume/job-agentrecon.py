import subprocess, os

os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print(sh("grep -n 'job_id\\|def submit\\|/submit\\|name' ~/joe-link/joe-link-linux.py | head -40"))
