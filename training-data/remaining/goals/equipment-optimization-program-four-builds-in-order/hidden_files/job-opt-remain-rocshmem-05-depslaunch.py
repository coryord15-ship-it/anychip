import subprocess, os
os.nice(10)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, timeout=900):
    out, rc = run(cmd, timeout)
    print(f"=== {label} rc={rc} ==="); print(out[:4000]); return out
show("build tools present?", "for t in autoconf automake libtoolize flex bison perl gfortran; do which $t || echo MISSING $t; done; ls /usr/share/aclocal/libtool.m4 2>&1 | head -1")
show("apt deps install", "sudo apt-get update -qq 2>&1 | tail -2; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq autoconf automake libtool flex bison gfortran libnuma-dev 2>&1 | tail -5; echo APT_RC=$?", timeout=1200)
SCRIPT = r'''#!/bin/bash
exec > ~/rocshmem-deps-build.log 2>&1
set -x
export MAKEFLAGS=-j8
mkdir -p ~/rocshmem-deps/src
cd ~/rocshmem-deps/src
echo "=== UCX CLONE ==="
[ -d ucx ] || git clone https://github.com/openucx/ucx.git -b v1.17.x --depth 1 ucx
cd ucx && ./autogen.sh && ./configure --prefix=~/rocshmem-deps/ucx --with-rocm=/opt/rocm --enable-mt && make -j8 && make -j8 install
echo "UCX_DONE rc=$?"
cd ~/rocshmem-deps/src
echo "=== OMPI CLONE ==="
[ -d ompi ] || git clone --recursive https://github.com/open-mpi/ompi.git -b v5.0.x --depth 1 ompi
cd ompi && ./autogen.pl && ./configure --prefix=~/rocshmem-deps/ompi --with-rocm=/opt/rocm --with-ucx=~/rocshmem-deps/ucx --disable-mpi-fortran && make -j8 && make -j8 install
echo "OMPI_DONE rc=$?"
echo "DEPS_BUILD_ALL_DONE"
'''
open("~/rocshmem-deps-build.sh","w").write(SCRIPT)
out, rc = run("chmod +x ~/rocshmem-deps-build.sh; nohup ~/rocshmem-deps-build.sh > /dev/null 2>&1 & echo DEPS_LAUNCHED; sleep 5; tail -5 ~/rocshmem-deps-build.log 2>/dev/null")
print("=== launch ==="); print(out)
print("[done] rocshmem-05-depslaunch")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
