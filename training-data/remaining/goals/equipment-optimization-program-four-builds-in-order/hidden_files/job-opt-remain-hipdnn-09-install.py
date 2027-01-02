import subprocess, os
os.nice(10)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
out, rc = run("cmake --install ~/hipdnn-build > ~/hipdnn-install.log 2>&1; echo INST_RC=$?")
print(out[-300:])
out, _ = run("find ~/hipdnn-gfx1201-1010-install -name '*.so*' -o -name '*.a' | sort; echo ---; du -sh ~/hipdnn-gfx1201-1010-install; ls ~/hipdnn-gfx1201-1010-install/include/ 2>/dev/null; ls ~/hipdnn-gfx1201-1010-install/lib/cmake/ 2>/dev/null")
print(out[:3000])
out, _ = run("find /opt/rocm/include /opt/rocm/lib -type f | sort | xargs sha256sum 2>/dev/null | sha256sum")
print("STOCK_ROCM_TREE_HASH_AFTER", out.strip()[:200], "(before: bac873ad6dbd87688bc7146fb69774f3ea812df4d6f3207d113e96e30e7e4b43)")
out, _ = run("cd ~/src/rocm-libraries && git status --porcelain | head -3; echo TREE_CHECK_DONE")
print(out)
print("[done] hipdnn-install")
import time; print("HOLD", flush=True); time.sleep(20)
