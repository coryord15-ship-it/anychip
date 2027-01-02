import subprocess, os
os.nice(10)
def show(label, cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
    print(f"=== {label} rc={r.returncode} ==="); print((r.stdout+r.stderr)[:4500])
show("arch strings in librocshmem.a", "strings ~/rocshmem-gfx1201-1010-install/lib/librocshmem.a | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c")
show("arch strings in xgrade binary", "strings ~/rocshmem-grade/xgrade | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c")
show("config header backends", "grep -E 'USE_IPC|USE_RO|USE_GDA|SINGLE_NODE' ~/rocshmem-gfx1201-1010-install/include/rocshmem/rocshmem_config.h | head; grep -E 'USE_IPC|USE_RO|SINGLE' ~/rocshmem-build-ipc/CMakeCache.txt | head")
show("ipc impl sources for gfx guards", "grep -rn 'gfx9\\|gfx10\\|__gfx\\|HSA_AMD_GPU_IPC|ipc' ~/src/rocshmem/src/ipc/backend_ipc.cpp 2>/dev/null | head -10; ls ~/src/rocshmem/src/ | head -30")
print("[done] rocshmem-13-diag")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
