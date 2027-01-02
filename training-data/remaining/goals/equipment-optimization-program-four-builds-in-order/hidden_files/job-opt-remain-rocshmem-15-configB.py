import subprocess, os, time
os.nice(10)
def run(cmd, timeout=1500):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
SCRIPT = """#!/bin/bash
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export MPI_ROOT=~/rocshmem-deps/ompi UCX_ROOT=~/rocshmem-deps/ucx
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:$LD_LIBRARY_PATH
mkdir -p ~/rocshmem-build-ro && cd ~/rocshmem-build-ro
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocshmem-ro-install \\
 -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_FUNCTIONAL_TESTS=OFF -DBUILD_UNIT_TESTS=OFF \\
 -DDEBUG=OFF -DPROFILE=OFF -DUSE_GDA=OFF -DUSE_RO=ON -DUSE_IPC=ON -DUSE_THREADS=OFF \\
 -DUSE_WF_COAL=OFF -DUSE_HDP_FLUSH=OFF -DUSE_HDP_FLUSH_HOST_SIDE=OFF \\
 -DGPU_TARGETS=gfx1201\\;gfx1010 -DCMAKE_PREFIX_PATH=/opt/rocm ~/src/rocshmem > cfgB.log 2>&1
echo CFG_B_RC=$?
tail -15 cfgB.log
if [ -f Makefile ]; then cmake --build . --parallel 8 > buildB.log 2>&1; echo BUILD_B_RC=$?; tail -6 buildB.log; cmake --install . > installB.log 2>&1; echo INSTALL_B_RC=$?; ls -la ~/rocshmem-ro-install/lib/ 2>/dev/null; fi
"""
open("~/rocshmem-cfgB.sh","w").write(SCRIPT)
out, rc = run("bash ~/rocshmem-cfgB.sh 2>&1", timeout=2400)
print(out[-5500:])
print("[done] rocshmem-15-configB")
print("CAPTURE_HOLD", flush=True); time.sleep(20)
