import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-grade && sed -i 's/auto shp = pshapes.get(names\\[i\\].c_str());/auto shp = pshapes[names[i]];/; s/params.add(names\\[i\\].c_str(), allocs.back());/params.add(names[i], allocs.back());/; s/printf(\"ALLOC param %s\\\\n\", names\\[i\\].c_str());/printf(\"ALLOC param %s\\\\n\", names[i]);/' harness3.cpp && grep -n 'pshapes\\[' harness3.cpp; /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o harness3 harness3.cpp -L~/migraphx-gfx1010-install/lib -L~/migraphx-gfx1010-install/lib/migraphx/lib -L/opt/rocm/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_c -lamdhip64 > harness3-build.log 2>&1; echo BUILD_RC=$?; grep -E 'error|undefined' harness3-build.log | head -6; ls -la harness3 2>&1 | head -1",timeout=900)
print("BUILD3", o[-1200:])
rc,o=run("cd ~/migraphx-grade && timeout 600 ./harness3 relu.onnx X_relu.npy ref_relu.npy 2>&1; echo RUN_RC=$?",timeout=700)
print("=== GRADE RELU ===\n", o[-1800:])
rc,o=run("cd ~/migraphx-grade && LD_LIBRARY_PATH=~/rocblas-gfx1010-install/lib:$LD_LIBRARY_PATH ROCBLAS_TENSILE_LIBPATH=~/rocblas-gfx1010-install/lib/rocblas/library timeout 600 ./harness3 chain.onnx X_chain.npy ref_chain.npy 2>&1; echo RUN_RC=$?",timeout=700)
print("=== GRADE CHAIN (side rocBLAS) ===\n", o[-2000:])
rc,o=run("cd ~/migraphx-grade && timeout 600 ./harness3 chain.onnx X_chain.npy ref_chain.npy 2>&1 | tail -4; echo RUN_RC=${PIPESTATUS[0]}",timeout=700)
print("=== GRADE CHAIN (stock rocBLAS, for the record) ===\n", o[-900:])
print("[done] grade12")
print("HOLD",flush=True); time.sleep(15)
