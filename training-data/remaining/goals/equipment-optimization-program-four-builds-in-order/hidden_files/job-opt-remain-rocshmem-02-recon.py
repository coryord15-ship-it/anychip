import subprocess, os, time
os.nice(10)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, timeout=600):
    out, rc = run(cmd, timeout)
    print(f"=== {label} rc={rc} ==="); print(out[:5500]); return out
# wait for detached clone
for i in range(40):
    out, rc = run("cat ~/src/rocshmem-clone.log 2>/dev/null | tail -3; ls -d ~/src/rocshmem/.git 2>/dev/null && du -sh ~/src/rocshmem 2>/dev/null")
    if ".git" in out and i > 2:
        o2, _ = run("cd ~/src/rocshmem && git rev-parse --is-inside-work-tree && git log --oneline -1 2>&1 | head -2")
        if "true" in o2: print("CLONE_READY", o2); break
    print(f"[hb] waiting clone {i}"); time.sleep(15)
show("checkout 7.2 branch", "cd ~/src/rocshmem && git fetch origin release/rocm-rel-7.2 2>&1 | tail -2; git checkout release/rocm-rel-7.2 2>&1 | tail -3; git rev-parse HEAD; git log --oneline -3")
show("tree", "cd ~/src/rocshmem && ls; echo ---; find . -maxdepth 2 -type d | sort | head -60")
show("README", "sed -n '1,200p' ~/src/rocshmem/README.md")
print("[done] rocshmem-02-recon-a")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
