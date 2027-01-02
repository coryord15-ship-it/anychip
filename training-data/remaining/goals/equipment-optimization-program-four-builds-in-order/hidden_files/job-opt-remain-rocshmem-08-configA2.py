import subprocess, os
os.nice(10)
SCRIPT = """#!/bin/bash
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export MPI_ROOT=~/rocshmem-deps/ompi UCX_ROOT=~/rocshmem-deps/ucx
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:$LD_LIBRARY_PATH
mkdir -p ~/rocshmem-build-ipc && cd ~/rocshmem-build-ipc
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocshmem-gfx1201-1010-install \\
 -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_FUNCTIONAL_TESTS=ON -DBUILD_UNIT_TESTS=ON \\
 -DDEBUG=OFF -DPROFILE=OFF -DUSE_GDA=OFF -DUSE_RO=OFF -DUSE_IPC=ON -DUSE_THREADS=OFF \\
 -DUSE_WF_COAL=OFF -DUSE_HDP_FLUSH=OFF -DUSE_HDP_FLUSH_HOST_SIDE=OFF -DUSE_SINGLE_NODE=ON \\
 -DGPU_TARGETS=gfx1201\\;gfx1010 -DCMAKE_PREFIX_PATH=/opt/rocm ~/src/rocshmem > cfgA.log 2>&1
echo CFG_RC=$?
tail -45 cfgA.log
"""
open("~/rocshmem-cfgA.sh","w").write(SCRIPT)
r = subprocess.run("bash ~/rocshmem-cfgA.sh", shell=True, capture_output=True, text=True, timeout=1200)
print((r.stdout + r.stderr)[-5500:])
print("[done] rocshmem-08-configA2")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
