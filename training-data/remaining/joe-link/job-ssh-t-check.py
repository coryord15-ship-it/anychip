import subprocess

print("ssh -T check starting", flush=True)
r = subprocess.run(
    ["ssh", "-T", "-o", "StrictHostKeyChecking=accept-new",
     "-o", "ConnectTimeout=20", "git@github.com"],
    capture_output=True, text=True, timeout=60,
)
print("exit:", r.returncode, flush=True)
print("stdout:", r.stdout, flush=True)
print("stderr:", r.stderr, flush=True)
print("ssh -T check done", flush=True)
