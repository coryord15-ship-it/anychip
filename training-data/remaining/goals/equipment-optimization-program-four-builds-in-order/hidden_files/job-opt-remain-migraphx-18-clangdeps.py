import subprocess, time, os
try: os.nice(10)
except: pass
def run(c,timeout=600):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
print(run("grep -nE 'eval\\(|add\\(const char|program_parameters' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp | head -12; sed -n '920,960p' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp"))
DEPS=r'''
set -x
export CC=/opt/rocm/llvm/bin/clang CXX=/opt/rocm/llvm/bin/clang++ OMP_NUM_THREADS=8
D=~/migraphx-deps; cd $D/src
rm -rf absl-b2 pb-b2
cmake -S abseil-cpp -B absl-b2 -DCMAKE_INSTALL_PREFIX=$D/install -DABSL_ENABLE_INSTALL=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > absl2.log 2>&1 && cmake --build absl-b2 -j8 >> absl2.log 2>&1 && cmake --install absl-b2 >> absl2.log 2>&1; echo ABSL2_RC=$?
cmake -S protobuf -B pb-b2 -DCMAKE_INSTALL_PREFIX=$D/install -DCMAKE_PREFIX_PATH=$D/install -Dprotobuf_BUILD_TESTS=Off -DCMAKE_POSITION_INDEPENDENT_CODE=On -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > pb2.log 2>&1 && cmake --build pb-b2 -j8 >> pb2.log 2>&1 && cmake --install pb-b2 >> pb2.log 2>&1; echo PB2_RC=$?
echo CLANG_DEPS_DONE
'''
open("~/migraphx-clangdeps.sh","w").write(DEPS)
print(run("nohup bash ~/migraphx-clangdeps.sh > ~/migraphx-clangdeps.log 2>&1 & echo LAUNCHED"))
print("[done] clangdeps")
print("HOLD",flush=True); time.sleep(15)
