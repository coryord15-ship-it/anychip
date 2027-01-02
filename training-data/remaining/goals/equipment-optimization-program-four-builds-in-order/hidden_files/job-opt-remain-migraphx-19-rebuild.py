import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("grep -E '_RC=|CLANG_DEPS_DONE' ~/migraphx-clangdeps.log; pgrep -fc migraphx-clangdeps || echo NO_PROC",timeout=120)
print("DEPSSTAT", o[-500:])
CFG=r'''
export OMP_NUM_THREADS=8
rm -rf ~/migraphx-build2
cmake -S ~/src/AMDMIGraphX -B ~/migraphx-build2 -G Ninja \
 -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_INSTALL_PREFIX=~/migraphx-gfx1010-install \
 -DCMAKE_PREFIX_PATH="~/migraphx-deps/install;/opt/rocm" \
 -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
 -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
 -DCMAKE_CXX_FLAGS=-I~/migraphx-deps/install/include \
 -DCMAKE_C_FLAGS=-I~/migraphx-deps/install/include \
 -DGPU_TARGETS=gfx1010 \
 -DMIGRAPHX_ENABLE_MLIR=OFF \
 -DMIGRAPHX_USE_COMPOSABLEKERNEL=OFF \
 -DMIGRAPHX_ENABLE_PYTHON=OFF \
 -DBUILD_TESTING=OFF \
 > ~/migraphx-configure2.log 2>&1
echo CFG2_RC=$?; tail -2 ~/migraphx-configure2.log
'''
rc,o=run(CFG,timeout=900); print(o[-800:])
rc,o=run("cd ~/migraphx-build2 && timeout 2400 ninja -j8 > ~/migraphx-build-b2.log 2>&1; echo BUILD_B2_RC=$?; grep 'error:' ~/migraphx-build-b2.log | sort -u | head -5; grep -oE '^\\[[0-9]+/[0-9]+\\]' ~/migraphx-build-b2.log | tail -1",timeout=2800)
print(o[-2000:])
print("[done] rebuild")
print("HOLD",flush=True); time.sleep(15)
