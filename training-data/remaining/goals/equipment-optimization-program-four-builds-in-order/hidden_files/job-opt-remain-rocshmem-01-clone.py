import subprocess, os
os.nice(10)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, timeout=600):
    out, rc = run(cmd, timeout)
    print(f"=== {label} rc={rc} ==="); print(out[:5000]); return out
show("stock hash baseline", "find /opt/rocm/include /opt/rocm/lib -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null | sha256sum; ls /opt/rocm/lib/librocshmem* 2>&1; ls -d ~/src/rocshmem 2>&1", timeout=900)
show("tools", "which git cmake ninja mpicc mpirun ompi_info ucx_info 2>&1; cmake --version | head -1; /opt/rocm/bin/hipcc --version 2>&1 | head -2; ls /usr/lib/x86_64-linux-gnu/libmpi* /usr/lib/x86_64-linux-gnu/openmpi* 2>&1 | head; apt list --installed 2>/dev/null | grep -iE 'openmpi|mpich|ucx|ibverbs-dev|rdma-core' | head")
show("remote refs", "git ls-remote --heads --tags https://github.com/ROCm/rocSHMEM.git 2>&1 | head -80", timeout=300)
# detached clone (out-of-queue background transfer)
out, rc = run("if [ -d ~/src/rocshmem/.git ]; then echo ALREADY_CLONED; else nohup git clone https://github.com/ROCm/rocSHMEM.git ~/src/rocshmem > ~/src/rocshmem-clone.log 2>&1 & echo CLONE_LAUNCHED pid $!; fi")
print("=== clone launch ==="); print(out)
print("[done] rocshmem-01-clone")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
