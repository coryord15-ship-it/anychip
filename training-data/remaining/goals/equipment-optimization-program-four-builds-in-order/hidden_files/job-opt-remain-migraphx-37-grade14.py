import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
H5=r'''
#include <migraphx/program.hpp>
#include <migraphx/onnx.hpp>
#include <migraphx/gpu/target.hpp>
#include <migraphx/argument.hpp>
#include <migraphx/shape.hpp>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <unistd.h>
static std::vector<float> loadnpy(const char* path, std::vector<size_t>& dims){
    std::ifstream f(path, std::ios::binary);
    f.seekg(8); uint16_t hl=0; f.read((char*)&hl,2); std::string h(hl,' '); f.read(&h[0],hl);
    bool fortran = h.find("'fortran_order': True")!=std::string::npos;
    auto sp=h.find("'shape': ("); auto ep=h.find(")",sp); std::string sh=h.substr(sp+10,ep-sp-10);
    dims.clear(); size_t n=1; std::stringstream ss(sh); std::string tok;
    while(std::getline(ss,tok,',')){ tok.erase(remove_if(tok.begin(),tok.end(),::isspace),tok.end()); if(!tok.empty()){ dims.push_back(std::stoul(tok)); n*=dims.back(); } }
    std::vector<float> v(n); f.read((char*)v.data(), n*4);
    if(fortran && dims.size()==2){ std::vector<float> t(n); for(size_t i=0;i<dims[0];i++) for(size_t j=0;j<dims[1];j++) t[i*dims[1]+j]=v[j*dims[0]+i]; return t; }
    return v; }
int main(int argc,char**argv){
    int n=0; hipGetDeviceCount(&n); int ord=-1;
    for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i); printf("DEV %d %s arch=%s\n",i,p.name,p.gcnArchName); if(strstr(p.name,"5700")&&strstr(p.gcnArchName,"gfx1010")) ord=i; }
    if(ord<0){ printf("TARGET_NOT_FOUND\n"); return 3; }
    hipSetDevice(ord); printf("USING ordinal=%d (5700 XT gfx1010)\n",ord); fflush(stdout);
    migraphx::program prog = migraphx::parse_onnx(argv[1]);
    printf("PARSE OK\n"); fflush(stdout);
    prog.compile(migraphx::gpu::target{});
    printf("COMPILE GPU OK\n"); fflush(stdout);
    std::vector<size_t> xd; auto xv=loadnpy(argv[2],xd);
    migraphx::shape xs{migraphx::shape::float_type, xd};
    migraphx::argument xa(xs, xv.data());
    auto outs = prog.eval({{"X", xa}});
    printf("EVAL OK nouts=%zu\n", outs.size()); fflush(stdout);
    auto got = outs[0].to_vector<float>();
    std::vector<size_t> rd; auto ref=loadnpy(argv[3],rd);
    double mx=0, mxr=0; for(size_t i=0;i<got.size()&&i<ref.size();i++){ double d=std::abs((double)got[i]-(double)ref[i]); mx=std::max(mx,d); mxr=std::max(mxr, d/(std::abs((double)ref[i])+1e-12)); }
    printf("GRADE n=%zu maxabs=%.9g maxrel=%.9g VERDICT %s | got:", got.size(), mx, mxr, (mx<1e-4?"PASS":"FAIL"));
    for(auto v: got) printf(" %.4f", v); printf("\n"); fflush(stdout);
    _exit(0); }
'''
open("~/migraphx-grade/harness5.cpp","w").write(H5)
INC="-I~/src/AMDMIGraphX/src/include -I~/src/AMDMIGraphX/src/targets/gpu/include -I~/src/AMDMIGraphX/src/targets/ref/include -I~/src/AMDMIGraphX/src/onnx/include -I~/migraphx-build2/src/include -I~/migraphx-build2/src/targets/gpu/include -I~/migraphx-build2/src/onnx/include -I~/migraphx-deps/install/include -I/opt/rocm/include"
rc,o=run(f"cd ~/migraphx-grade && /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ {INC} -o harness5 harness5.cpp -L~/migraphx-gfx1010-install/lib/migraphx/lib -L/opt/rocm/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib -lmigraphx_onnx -lmigraphx_gpu -lmigraphx -lamdhip64 > harness5-build.log 2>&1; echo BUILD_RC=$?; grep -E 'error|undefined' harness5-build.log | head -8; ls -la harness5 2>&1 | head -1",timeout=900)
print("BUILD5", o[-1500:])
for name,model,x,ref,env in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy",{}),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy",{"LD_LIBRARY_PATH":"~/rocblas-gfx1010-install/lib:~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib","ROCBLAS_TENSILE_LIBPATH":"~/rocblas-gfx1010-install/lib/rocblas/library"})]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 300 ./harness5 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=400,env=env)
    print(f"=== GRADE {name} ===\n", o[-1600:])
print("[done] grade14")
print("HOLD",flush=True); time.sleep(15)
