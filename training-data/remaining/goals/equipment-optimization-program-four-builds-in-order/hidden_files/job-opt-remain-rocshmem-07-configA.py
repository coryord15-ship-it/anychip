import subprocess, os
os.nice(10)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
env = ("export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH; "
       "export MPI_ROOT=~/rocshmem-deps/ompi UCX_ROOT=~/rocshmem-deps/ucx; "
       "export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:$LD_LIBRARY_PATH; ")
out, rc = run(env + "~/rocshmem-deps/ompi/bin/mpirun --version | head -2; ~/rocshmem-deps/ucx/bin/ucx_info -v 2>/dev/null | head -3; ls ~/rocshmem-deps/ucx/lib/ucx/libuct_rocm* 2>/dev/null; ls ~/rocshmem-deps/ucx/lib/ | grep -i rocm")
print("=== deps verify ==="); print(out[:2000])
cmd = (env + "mkdir -p ~/rocshmem-build-ipc && cd ~/rocshmem-build-ipc && cmake "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocshmem-gfx1201-1010-install "
 "-DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_FUNCTIONAL_TESTS=ON -DBUILD_UNIT_TESTS=ON "
 "-DDEBUG=OFF -DPROFILE=OFF -DUSE_GDA=OFF -DUSE_RO=OFF -DUSE_IPC=ON -DUSE_THREADS=OFF "
 "-DUSE_WF_COAL=OFF -DUSE_HDP_FLUSH=OFF -DUSE_HDP_FLUSH_HOST_SIDE=OFF -DUSE_SINGLE_NODE=ON "
 "-DGPU_TARGETS='gfx1201;gfx1010' -DCMAKE_PREFIX_PATH=/opt/rocm ~/src/rocshmem 2>&1 | tail -40; echo CFG_RC=${PIPESTATUS[0]}")
out, rc = run("bash -c " + repr(cmd), timeout=1200)
print("=== CONFIG A (ipc_single flags) ==="); print(out[-5000:])
print("[done] rocshmem-07-configA")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
