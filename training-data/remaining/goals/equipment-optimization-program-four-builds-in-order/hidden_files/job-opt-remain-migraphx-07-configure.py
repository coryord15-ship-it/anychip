import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=1200):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("tail -20 ~/migraphx-deps/src/msgpack.log; ls /usr/lib/x86_64-linux-gnu/cmake/msgpack-cxx/ 2>/dev/null; grep -r VERSION /usr/lib/x86_64-linux-gnu/cmake/msgpack-cxx/msgpack-cxx-config-version.cmake 2>/dev/null | head -2; ls ~/migraphx-deps/install/include/ | head")
print("MSGPACK_DIAG", o[-1500:])
CFG=r'''
export OMP_NUM_THREADS=8
rm -rf ~/migraphx-build
cmake -S ~/src/AMDMIGraphX -B ~/migraphx-build -G Ninja \
 -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_INSTALL_PREFIX=~/migraphx-gfx1010-install \
 -DCMAKE_PREFIX_PATH="~/migraphx-deps/install;/opt/rocm" \
 -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
 -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
 -DGPU_TARGETS=gfx1010 \
 -DMIGRAPHX_ENABLE_MLIR=OFF \
 -DMIGRAPHX_USE_COMPOSABLEKERNEL=OFF \
 -DMIGRAPHX_ENABLE_PYTHON=OFF \
 -DBUILD_TESTING=OFF \
 > ~/migraphx-configure.log 2>&1
echo CFG_RC=$?
tail -25 ~/migraphx-configure.log
'''
rc,o=run(CFG,timeout=1500); print(o[-3500:])
print("[done] configure")
print("HOLD",flush=True); time.sleep(15)
