import subprocess, os, time
os.nice(10)
SCRIPT = """#!/bin/bash
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export MPI_ROOT=~/rocshmem-deps/ompi UCX_ROOT=~/rocshmem-deps/ucx
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:$LD_LIBRARY_PATH
cd ~/rocshmem-build-ipc
cmake --build . --parallel 8 > buildA.log 2>&1
echo BUILD_RC=$?
cmake --install . > installA.log 2>&1
echo INSTALL_RC=$?
"""
open("~/rocshmem-buildA.sh","w").write(SCRIPT)
p = subprocess.Popen("bash ~/rocshmem-buildA.sh", shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
t0=time.time()
while p.poll() is None:
    if time.time()-t0 > 3000: p.kill(); print("BUILD_SLICE_TIMEOUT"); break
    print(f"[hb] building {int(time.time()-t0)}s", flush=True); time.sleep(60)
print("BUILD_SLICE_DONE rc=", p.poll())
r = subprocess.run("tail -25 ~/rocshmem-build-ipc/buildA.log; echo ---INSTALL---; tail -8 ~/rocshmem-build-ipc/installA.log 2>/dev/null; ls -la ~/rocshmem-gfx1201-1010-install/lib/ 2>/dev/null", shell=True, capture_output=True, text=True)
print(r.stdout[-5000:])
print("[done] rocshmem-09-buildA")
print("CAPTURE_HOLD", flush=True); time.sleep(20)
