import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("ls -d ~/*rocblas* ~/*1010* 2>/dev/null; find ~ -maxdepth 4 -name 'TensileLibrary_lazy_gfx1010*' 2>/dev/null | head -5; find ~ -maxdepth 5 -path '*rocblas/library*' -name '*.dat' 2>/dev/null | grep -i 1010 | head -3",timeout=300)
print("SIDE_ROCBLAS", o[-1200:])
H3=r'''
#include <migraphx/migraphx.hpp>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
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
    auto prog = migraphx::parse_onnx(argv[1]);
    printf("PARSE OK\n"); fflush(stdout);
    prog.compile(migraphx::target("gpu"));
    printf("COMPILE GPU OK\n"); fflush(stdout);
    std::vector<size_t> xd; auto xv=loadnpy(argv[2],xd);
    migraphx::shape xs{migraphx_shape_float_type, xd};
    migraphx::argument xa(xs, xv.data());
    migraphx::program_parameters params; params.add("X", xa);
    auto pshapes = prog.get_parameter_shapes();
    auto names = pshapes.names();
    std::vector<migraphx::argument> allocs;
    for(size_t i=0;i<names.size();i++){
        if(names[i]=="X") continue;
        auto shp = pshapes.get(names[i].c_str());
        allocs.emplace_back(shp);
        params.add(names[i].c_str(), allocs.back());
        printf("ALLOC param %s\n", names[i].c_str()); fflush(stdout);
    }
    auto outs = prog.eval(params);
    printf("EVAL OK nouts=%zu\n", outs.size()); fflush(stdout);
    // output may be outs[0], or the allocated #output_0 argument
    migraphx::argument oarg = outs.size()? outs[0] : allocs.back();
    auto oshape = oarg.get_shape();
    size_t on=1; for(auto L: oshape.lengths()) on*=L;
    std::vector<float> got(on); std::memcpy(got.data(), oarg.data(), on*4);
    printf("RUN OK n=%zu\n", on); fflush(stdout);
    std::vector<size_t> rd; auto ref=loadnpy(argv[3],rd);
    double mx=0, mxr=0; for(size_t i=0;i<got.size()&&i<ref.size();i++){ double d=std::abs((double)got[i]-(double)ref[i]); mx=std::max(mx,d); mxr=std::max(mxr, d/(std::abs((double)ref[i])+1e-12)); }
    printf("GRADE n=%zu maxabs=%.9g maxrel=%.9g VERDICT %s\n", got.size(), mx, mxr, (mx<1e-4?"PASS":"FAIL"));
    return 0; }
'''
open("~/migraphx-grade/harness3.cpp","w").write(H3)
rc,o=run("cd ~/migraphx-grade && /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o harness3 harness3.cpp -L~/migraphx-gfx1010-install/lib -L~/migraphx-gfx1010-install/lib/migraphx/lib -L/opt/rocm/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_c -lamdhip64 > harness3-build.log 2>&1; echo BUILD_RC=$?; grep -E 'error|undefined' harness3-build.log | head -6; ls -la harness3 2>&1 | head -1",timeout=900)
print("BUILD3", o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness3 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
print("[done] grade10")
print("HOLD",flush=True); time.sleep(15)
