import subprocess, os

d = os.path.expanduser("~/anychip-live")
print("dir exists:", os.path.isdir(d), flush=True)
r = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"],
                   capture_output=True, text=True, timeout=60)
print("HEAD:", r.stdout.strip(), "exit", r.returncode, flush=True)
r = subprocess.run(["git", "-C", d, "status", "--porcelain"],
                   capture_output=True, text=True, timeout=60)
print("dirty lines:", len([l for l in r.stdout.splitlines() if l.strip()]), flush=True)
r = subprocess.run(["git", "-C", d, "log", "--oneline", "-1"],
                   capture_output=True, text=True, timeout=60)
print("top:", r.stdout.strip(), flush=True)
print("done", flush=True)
