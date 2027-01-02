import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
PATCH=r'''
f="~/migraphx-grade/harness5.cpp"; s=open(f).read()
old='''    migraphx::argument xa(xs, xv.data());
    auto outs = prog.eval({{"X", xa}});
    printf("EVAL OK nouts=%zu\\n", outs.size()); fflush(stdout);
    auto got = outs[0].to_vector<float>();'''
new='''    migraphx::argument xa(xs, xv.data());
    std::unordered_map<std::string, migraphx::argument> params;
    params["X"] = xa;
    migraphx::argument outarg;
    for(auto&& name : prog.get_parameter_names()){
        if(name == "X") continue;
        auto shp = prog.get_parameter_shape(name);
        params[name] = migraphx::argument{shp};
        if(name.find("#output") != std::string::npos) outarg = params[name];
        printf("ALLOC param %s\\n", name.c_str()); fflush(stdout);
    }
    auto outs = prog.eval(params);
    printf("EVAL OK nouts=%zu\\n", outs.size()); fflush(stdout);
    auto got = outarg.to_vector<float>();
    printf("OUTARG n=%zu evalout n=%zu\\n", got.size(), outs.size()); fflush(stdout);'''
assert old in s; s=s.replace(old,new)
s=s.replace("#include <unistd.h>","#include <unistd.h>\n#include <unordered_map>\n#include <string>")
open(f,"w").write(s); print("PATCHED_H5")
'''
open("/tmp/patch5.py","w").write(PATCH); rc,o=run("python3 /tmp/patch5.py"); print(o[-300:])
INC="-I~/src/AMDMIGraphX/src/include -I~/src/AMDMIGraphX/src/targets/gpu/include -I~/src/AMDMIGraphX/src/targets/ref/include -I~/src/AMDMIGraphX/src/onnx/include -I~/migraphx-build2/src/include -I~/migraphx-build2/src/targets/gpu/include -I~/migraphx-build2/src/onnx/include -I~/migraphx-deps/install/include -I/opt/rocm/include"
rc,o=run(f"cd ~/migraphx-grade && /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ {INC} -o harness5 harness5.cpp -L~/migraphx-gfx1010-install/lib/migraphx/lib -L/opt/rocm/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib -lmigraphx_onnx -lmigraphx_gpu -lmigraphx -lamdhip64 > harness5-build.log 2>&1; echo BUILD_RC=$?; grep -E 'error|undefined' harness5-build.log | head -8; ls -la harness5 2>&1 | head -1",timeout=900)
print("BUILD5", o[-1200:])
for name,model,x,ref,env in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy",{}),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy",{"LD_LIBRARY_PATH":"~/rocblas-gfx1010-install/lib:~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib","ROCBLAS_TENSILE_LIBPATH":"~/rocblas-gfx1010-install/lib/rocblas/library"})]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 300 ./harness5 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=400,env=env)
    print(f"=== GRADE {name} ===\n", o[-1600:])
print("[done] grade15")
print("HOLD",flush=True); time.sleep(15)
