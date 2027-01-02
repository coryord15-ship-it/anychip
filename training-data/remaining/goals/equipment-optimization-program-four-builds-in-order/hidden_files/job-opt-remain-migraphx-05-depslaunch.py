import subprocess, time, os
try: os.nice(10)
except: pass
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
print(run(f"sed -n '50,70p' {S}/src/targets/gpu/CMakeLists.txt; echo ---MLIR---; sed -n '245,272p' {S}/src/targets/gpu/CMakeLists.txt; echo ---USE_MLIR_DEF---; grep -rn 'MIGRAPHX_USE_MLIR' {S}/src/ {S}/CMakeLists.txt 2>/dev/null | head -8"))
print(run("ls /usr/include/google/protobuf/message.h 2>&1; ls /usr/lib/x86_64-linux-gnu/cmake/protobuf/ 2>/dev/null | head -3; ls /usr/include/half* /usr/local/include/half* 2>/dev/null; find /opt/rocm/include -maxdepth 1 -name 'half*'; python3 --version; which git cmake ninja; cmake --version | head -1"))
DEPS=r'''
set -x
export CMAKE_BUILD_PARALLEL_LEVEL=8 OMP_NUM_THREADS=8
D=~/migraphx-deps; mkdir -p $D/src $D/install; cd $D/src
clone(){ [ -d "$2" ] || git clone --depth 1 --branch "$1" "$3" "$2"; }
clone rocm-5.6.0 half https://github.com/ROCm/half.git
clone v3.8.0 json https://github.com/nlohmann/json.git
clone cpp-3.3.0 msgpack-c https://github.com/msgpack/msgpack-c.git
clone 20250512.0 abseil-cpp https://github.com/abseil/abseil-cpp.git
clone v30.0 protobuf https://github.com/protocolbuffers/protobuf.git
[ -f sqlite.tar.gz ] || curl -sL -o sqlite.tar.gz https://www.sqlite.org/2025/sqlite-autoconf-3500400.tar.gz
[ -d sqlite-autoconf-3500400 ] || tar xzf sqlite.tar.gz
echo "=== BUILD half/json/msgpack (header/cmake installs) ==="
cmake -S half -B half-b -DCMAKE_INSTALL_PREFIX=$D/install -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > half.log 2>&1; cmake --install half-b >> half.log 2>&1; echo HALF_RC=$?
cmake -S json -B json-b -DCMAKE_INSTALL_PREFIX=$D/install -DJSON_BuildTests=Off -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > json.log 2>&1; cmake --install json-b >> json.log 2>&1; echo JSON_RC=$?
cmake -S msgpack-c -B msgpack-b -DCMAKE_INSTALL_PREFIX=$D/install -DMSGPACK_BUILD_TESTS=Off -DMSGPACK_BUILD_EXAMPLES=Off -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > msgpack.log 2>&1; cmake --install msgpack-b >> msgpack.log 2>&1; echo MSGPACK_RC=$?
echo "=== BUILD sqlite3 ==="
cd sqlite-autoconf-3500400 && ./configure --prefix=$D/install > ../sqlite.log 2>&1 && make -j8 >> ../sqlite.log 2>&1 && make install >> ../sqlite.log 2>&1; echo SQLITE_RC=$?; cd ..
echo "=== BUILD abseil ==="
cmake -S abseil-cpp -B absl-b -DCMAKE_INSTALL_PREFIX=$D/install -DABSL_ENABLE_INSTALL=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > absl.log 2>&1 && cmake --build absl-b -j8 >> absl.log 2>&1 && cmake --install absl-b >> absl.log 2>&1; echo ABSL_RC=$?
echo "=== BUILD protobuf ==="
cmake -S protobuf -B pb-b -DCMAKE_INSTALL_PREFIX=$D/install -DCMAKE_PREFIX_PATH=$D/install -Dprotobuf_BUILD_TESTS=Off -DCMAKE_POSITION_INDEPENDENT_CODE=On -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > pb.log 2>&1 && cmake --build pb-b -j8 >> pb.log 2>&1 && cmake --install pb-b >> pb.log 2>&1; echo PB_RC=$?
ls $D/install/lib/cmake/ 2>/dev/null; du -sh $D/install
echo DEPS_ALL_DONE
'''
open("~/migraphx-deps-build.sh","w").write(DEPS)
print(run("nohup bash ~/migraphx-deps-build.sh > ~/migraphx-deps.log 2>&1 & echo LAUNCHED; sleep 2; head -5 ~/migraphx-deps.log"))
# flip phases item1 done / item2 running on box copy
FLIP=r'''
import json
p="~/joe-link/opt-migraphx-phases.json"; d=json.load(open(p))
d["items"][0]["state"]="done"; d["items"][0]["note"]="DONE \u2014 tab live (/watch shows MIGRAPHX, SHMEM LATENCY gone, /opt/migraphx serving). Clone DONE detached: ROCm/AMDMIGraphX branch release/rocm-rel-7.2 @ dd11a7555dcd1b464c77aeac051cc703317301fc \u2014 the same commit as tag rocm-7.2.4^{}, matching installed ROCm 7.2.4 / MIGraphX 3.0.70204. 42 MB shallow, HEAD verified."
d["items"][1]["state"]="running"; d["items"][1]["note"]="Recon DONE: CMake; GPU target via GPU_TARGETS (src/targets/gpu requires it) \u2014 set gfx1010 only. Deps from requirements.txt: half, nlohmann/json, msgpack-c, sqlite3, protobuf+abseil (ONNX parser), pybind11 (python only). Box already has: msgpack-cxx/TBB/Boost cmake pkgs, system libprotobuf runtime. Building the missing deps detached into ~/migraphx-deps. Grade vehicle: migraphx-driver (src/driver) \u2014 C++ path, avoids the stock python segfault path."
d["updated"]="2026-12-14T15:52:00"; json.dump(d,open(p,"w")); print("FLIPPED")
'''
open("/tmp/flip.py","w").write(FLIP); print(run("python3 /tmp/flip.py"))
print("[done] depslaunch")
print("HOLD",flush=True); time.sleep(15)
