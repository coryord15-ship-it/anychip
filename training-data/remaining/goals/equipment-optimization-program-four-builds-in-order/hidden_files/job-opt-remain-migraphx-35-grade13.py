import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
H4=r'''
#include <migraphx/migraphx.hpp>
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
static void grade(const char* tag, const std::vector<float>& got, const std::vector<float>& ref){
    double mx=0; for(size_t i=0;i<got.size()&&i<ref.size();i++) mx=std::max(mx,std::abs((double)got[i]-(double)ref[i]));
    printf("GRADE[%s] n=%zu maxabs=%.9g VERDICT %s | got:",tag,got.size(),mx,(mx<1e-4?"PASS":"FAIL"));
    for(auto v: got) printf(" %.4f", v); printf(" | ref:"); for(auto v: ref) printf(" %.4f", v); printf("\n"); fflush(stdout); }
int main(int argc,char**argv){
    int n=0; hipGetDeviceCount(&n); int ord=-1;
    for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i); if(strstr(p.name,"5700")&&strstr(p.gcnArchName,"gfx1010")) ord=i; }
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
    std::vector<migraphx::argument> allocs; std::vector<std::string> allocnames;
    for(size_t i=0;i<names.size();i++){
        if(std::string(names[i])=="X") continue;
        allocs.emplace_back(pshapes[names[i]]);
        allocnames.push_back(names[i]);
        params.add(names[i], allocs.back());
        printf("ALLOC param %s\n", names[i]); fflush(stdout);
    }
    auto outs = prog.eval(params);
    hipDeviceSynchronize();
    printf("EVAL OK nouts=%zu\n", outs.size()); fflush(stdout);
    std::vector<size_t> rd; auto ref=loadnpy(argv[3],rd);
    if(outs.size()){
        auto os=outs[0].get_shape(); size_t on=1; for(auto L: os.lengths()) on*=L;
        std::vector<float> g(on); std::memcpy(g.data(), outs[0].data(), on*4); grade("eval-out", g, ref);
    }
    for(size_t i=0;i<allocs.size();i++){
        auto os=allocs[i].get_shape(); size_t on=1; for(auto L: os.lengths()) on*=L;
        if(on!=ref.size()) continue;
        std::vector<float> g(on); std::memcpy(g.data(), allocs[i].data(), on*4); grade(allocnames[i].c_str(), g, ref);
    }
    printf("GRADE_DONE\n"); fflush(stdout);
    _exit(0); }
'''
open("~/migraphx-grade/harness4.cpp","w").write(H4)
rc,o=run("cd ~/migraphx-grade && /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o harness4 harness4.cpp -L~/migraphx-gfx1010-install/lib -L~/migraphx-gfx1010-install/lib/migraphx/lib -L/opt/rocm/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_c -lamdhip64 > harness4-build.log 2>&1; echo BUILD_RC=$?; grep -E 'error|undefined' harness4-build.log | head -6; ls -la harness4 2>&1 | head -1",timeout=900)
print("BUILD4", o[-1000:])
rc,o=run("cd ~/migraphx-grade && timeout 300 ./harness4 relu.onnx X_relu.npy ref_relu.npy 2>&1; echo RUN_RC=$?",timeout=400)
print("=== GRADE RELU ===\n", o[-1500:])
rc,o=run("cd ~/migraphx-grade && LD_LIBRARY_PATH=~/rocblas-gfx1010-install/lib ROCBLAS_TENSILE_LIBPATH=~/rocblas-gfx1010-install/lib/rocblas/library timeout 300 ./harness4 chain.onnx X_chain.npy ref_chain.npy 2>&1; echo RUN_RC=$?",timeout=400)
print("=== GRADE CHAIN (side rocBLAS) ===\n", o[-1800:])
print("[done] grade13")
print("HOLD",flush=True); time.sleep(15)
