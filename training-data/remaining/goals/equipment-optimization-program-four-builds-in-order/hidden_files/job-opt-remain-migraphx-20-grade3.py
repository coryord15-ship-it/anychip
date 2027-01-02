import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-build2 && ninja install > ~/migraphx-install2.log 2>&1; echo INSTALL2_RC=$?; cd ~/migraphx-grade && timeout 120 ~/migraphx-gfx1010-install/bin/migraphx-driver read relu.onnx 2>&1 | head -8; echo DRIVER_READ_RC=$?",timeout=400)
print("INSTALL+DRIVER", o[-1200:])
HARNESS=r'''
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
    migraphx::shape xs{migraphx::shape::float_type, xd};
    migraphx::argument xa(xs, xv.data());
    migraphx::program_parameters params; params.add("X", xa);
    auto outs = prog.eval(params);
    auto oarg = outs[0];
    auto oshape = oarg.get_shape();
    size_t on = oshape.get_lens().size() ? 1 : 1; for(auto L: oshape.get_lens()) on*=L;
    std::vector<float> got(on); std::memcpy(got.data(), oarg.data(), on*4);
    printf("RUN OK n=%zu\n", on); fflush(stdout);
    std::vector<size_t> rd; auto ref=loadnpy(argv[3],rd);
    double mx=0, mxr=0; for(size_t i=0;i<got.size()&&i<ref.size();i++){ double d=std::abs((double)got[i]-(double)ref[i]); mx=std::max(mx,d); mxr=std::max(mxr, d/(std::abs((double)ref[i])+1e-12)); }
    printf("GRADE n=%zu maxabs=%.9g maxrel=%.9g VERDICT %s\n", got.size(), mx, mxr, (mx<1e-5?"PASS":"FAIL"));
    return 0; }
'''
open("~/migraphx-grade/harness2.cpp","w").write(HARNESS)
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o ~/migraphx-grade/harness2 ~/migraphx-grade/harness2.cpp -L~/migraphx-gfx1010-install/lib -L~/migraphx-gfx1010-install/lib/migraphx/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_c -lamdhip64 2>&1 | head -10; ls -la ~/migraphx-grade/harness2",timeout=900)
print("HARNESS2_BUILD", o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness2 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
print("[done] grade3")
print("HOLD",flush=True); time.sleep(15)
