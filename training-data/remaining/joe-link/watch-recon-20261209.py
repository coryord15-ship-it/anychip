import os
import re
import subprocess
import time

# Job cwd is <agent>/jobs/<this job id>; the agent folder is 2 up.
job_dir = os.getcwd()
agent_dir = os.path.dirname(os.path.dirname(job_dir))
print("agent_dir:", agent_dir, flush=True)

p = os.path.join(agent_dir, "joe-link.py")
try:
    st = os.stat(p)
    print("disk joe-link.py size:", st.st_size,
          "mtime:", time.strftime("%Y-%m-%d %H:%M:%S",
                                  time.localtime(st.st_mtime)),
          flush=True)
    with open(p, encoding="utf-8", errors="replace") as f:
        head = f.read(200000)
    m = re.search(r'VERSION\s*=\s*"([^"]+)"', head)
    print("disk VERSION:", m.group(1) if m else "not found",
          flush=True)
    print("disk has /watch route:", '"/watch"' in head, flush=True)
except OSError as e:
    print("disk read failed:", e, flush=True)

try:
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Dropbox.exe"],
                       capture_output=True, text=True, timeout=20)
    print("dropbox running:", "Dropbox.exe" in (r.stdout or ""),
          flush=True)
except Exception as e:
    print("tasklist failed:", e, flush=True)
print("recon done", flush=True)
