import subprocess, os
os.nice(10)
def show(label, cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print(f"=== {label} rc={r.returncode} ==="); print((r.stdout+r.stderr)[:4200])
show("stock hash after", "find /opt/rocm/include /opt/rocm/lib -type f 2>/dev/null | sort | xargs sha256sum 2>/dev/null | sha256sum; ls /opt/rocm/lib/librocshmem* 2>&1")
show("source tree state", "cd ~/src/rocshmem && git rev-parse HEAD && git status --porcelain | head -5; echo CLEAN_CHECK_DONE; du -sh ~/rocshmem-gfx1201-1010-install ~/rocshmem-ro-install ~/rocshmem-deps")
show("interconnect evidence", "grep -rniE 'infiniband|ib verbs|ibverbs|rdma' ~/src/rocshmem/README.md ~/src/rocshmem/docs 2>/dev/null | head -12; echo ---GDA---; ls ~/src/rocshmem/src/gda/ 2>/dev/null | head; grep -rn 'mlx5\\|bnxt\\|ionic' ~/src/rocshmem/scripts/build_configs/gda 2>/dev/null | head -5; echo ---IPC---; grep -rn 'hipIpc\\|IpcGetMemHandle' ~/src/rocshmem/src/ipc/*.cpp ~/src/rocshmem/src/memory/*.cpp 2>/dev/null | head -6")
show("rocshmem_info", "export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:/opt/rocm/lib; ~/rocshmem-gfx1201-1010-install/bin/rocshmem_info 2>&1 | head -25")
print("[done] rocshmem-17-close")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
