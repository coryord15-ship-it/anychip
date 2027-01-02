import subprocess, os
os.nice(10)
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
print("STOCK_HASH_FINAL", run("find /opt/rocm/include /opt/rocm/lib -type f | sort | xargs sha256sum 2>/dev/null | sha256sum"))
print("TREE", run("cd ~/src/rocm-libraries && git rev-parse HEAD && git status --porcelain | head -3; echo TREE_DONE"))
print("INSTALL", run("du -sh ~/hipdnn-gfx1201-1010-install; ls -la ~/hipdnn-gfx1201-1010-install/lib/*.so; ls /opt/rocm/lib/libhipdnn* 2>&1 | head -1"))
print("[done] hipdnn-close")
import time; print("HOLD", flush=True); time.sleep(20)
