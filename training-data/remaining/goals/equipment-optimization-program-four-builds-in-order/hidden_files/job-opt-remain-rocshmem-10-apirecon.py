import subprocess, os
os.nice(10)
def show(label, cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
    print(f"=== {label} rc={r.returncode} ==="); print((r.stdout+r.stderr)[:5500])
S="~/src/rocshmem"
show("getmem example", f"sed -n '1,140p' {S}/examples/rocshmem_getmem_test.cc")
show("host API decls", f"grep -n 'rocshmem_init\\|rocshmem_my_pe\\|rocshmem_n_pes\\|rocshmem_malloc\\|rocshmem_barrier_all\\|rocshmem_finalize\\|ROCSHMEM_INIT' {S}/include/rocshmem/rocshmem.hpp 2>/dev/null | head -30; ls {S}/include/rocshmem/")
show("put/get device decls", f"grep -rn 'rocshmem_putmem\\|rocshmem_getmem\\|rocshmem_quiet\\|rocshmem_fence' {S}/include/rocshmem/*.hpp | head -20")
print("[done] rocshmem-10-apirecon")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
