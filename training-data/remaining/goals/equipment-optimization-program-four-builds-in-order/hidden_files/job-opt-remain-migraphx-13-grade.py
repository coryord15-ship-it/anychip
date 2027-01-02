import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=1200,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-build && ninja install > ~/migraphx-install.log 2>&1; echo INSTALL_RC=$?; ls ~/migraphx-gfx1010-install/bin/ ~/migraphx-gfx1010-install/lib/ | head -25; du -sh ~/migraphx-gfx1010-install")
print(o[-1500:])
rc,o=run("python3 -m venv ~/migraphx-grade-venv 2>&1 | tail -1; ~/migraphx-grade-venv/bin/pip install -q onnx==1.17.0 numpy==1.26.4 2>&1 | tail -2; ~/migraphx-grade-venv/bin/python -c 'import onnx; print(\"ONNX_PY\", onnx.__version__)'",timeout=900)
print(o[-800:])
MK=r'''
import onnx
from onnx import helper, TensorProto
import numpy as np
# Graph 1: Relu [2,3] (the sweep case)
X=helper.make_tensor_value_info("X",TensorProto.FLOAT,[2,3]); Y=helper.make_tensor_value_info("Y",TensorProto.FLOAT,[2,3])
g=helper.make_graph([helper.make_node("Relu",["X"],["Y"])],"relu",[X],[Y]); m=helper.make_model(g,producer_name="migraphx-grade",opset_imports=[helper.make_opsetid("",14)])
onnx.save(m,"~/migraphx-grade/relu.onnx")
# Graph 2: MatMul + Add + Relu chain: Y = relu(X @ W + B), X[2,4] W[4,3] B[3]
rng=np.random.default_rng(7)
W=rng.standard_normal((4,3)).astype(np.float32); B=rng.standard_normal((3,)).astype(np.float32)
np.save("~/migraphx-grade/W.npy",W); np.save("~/migraphx-grade/B.npy",B)
X2=helper.make_tensor_value_info("X",TensorProto.FLOAT,[2,4]); Y2=helper.make_tensor_value_info("Y",TensorProto.FLOAT,[2,3])
Wi=helper.make_tensor("W",TensorProto.FLOAT,[4,3],W.flatten().tolist()); Bi=helper.make_tensor("B",TensorProto.FLOAT,[3],B.flatten().tolist())
nodes=[helper.make_node("MatMul",["X","W"],["M"]),helper.make_node("Add",["M","B"],["A"]),helper.make_node("Relu",["A"],["Y"])]
g2=helper.make_graph(nodes,"chain",[X2],[Y2],[Wi,Bi]); m2=helper.make_model(g2,producer_name="migraphx-grade",opset_imports=[helper.make_opsetid("",14)])
onnx.save(m2,"~/migraphx-grade/chain.onnx")
Xv=np.array([[-1.0,2.0,-3.0],[4.0,-5.0,6.0]],dtype=np.float32); np.save("~/migraphx-grade/X_relu.npy",Xv)
Xc=rng.standard_normal((2,4)).astype(np.float32); np.save("~/migraphx-grade/X_chain.npy",Xc)
print("MODELS WRITTEN")
'''
run("mkdir -p ~/migraphx-grade")
open("~/migraphx-grade/mk.py","w").write(MK)
rc,o=run("~/migraphx-grade-venv/bin/python ~/migraphx-grade/mk.py"); print(o[-400:])
HARNESS=r'''
#include <migraphx/program.hpp>
#include <migraphx/load_save.hpp>
#include <migraphx/onnx/load.hpp>
#include <migraphx/gpu/target.hpp>
#include <migraphx/argument.hpp>
#include <migraphx/shape.hpp>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
static std::vector<float> loadnpy(const char* path, std::vector<size_t>& dims){
    std::ifstream f(path, std::ios::binary); std::string hdr; char c;
    // minimal npy v1 parser: skip magic(6)+ver(2)+hlen(2), read header dict for shape/fortran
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
    hipSetDevice(ord); printf("USING ordinal=%d (5700 XT gfx1010)\n",ord);
    const char* model=argv[1];
    auto prog = migraphx::onnx::load(model);
    printf("PARSE OK params:"); for(auto& nm: prog.get_parameter_names()) printf(" %s",nm.c_str()); printf("\n"); fflush(stdout);
    prog.compile(migraphx::gpu::target{});
    printf("COMPILE GPU OK\n"); fflush(stdout);
    std::vector<size_t> xd; auto xv=loadnpy(argv[2],xd);
    migraphx::shape xs{migraphx::shape::float_type, xd};
    migraphx::argument xa(xs, xv.data());
    auto outs = prog.run({{"X", xa}});
    auto got = outs[0].to_vector<float>();
    printf("RUN OK n=%zu first=%f\n", got.size(), got.empty()?0.f:got[0]);
    std::vector<size_t> rd; auto ref=loadnpy(argv[3],rd);
    double mx=0, mxr=0; for(size_t i=0;i<got.size()&&i<ref.size();i++){ double d=std::abs((double)got[i]-(double)ref[i]); mx=std::max(mx,d); mxr=std::max(mxr, d/(std::abs((double)ref[i])+1e-12)); }
    printf("GRADE n=%zu maxabs=%.9g maxrel=%.9g VERDICT %s\n", got.size(), mx, mxr, (mx<1e-5?"PASS":"FAIL"));
    return 0; }
'''
open("~/migraphx-grade/harness.cpp","w").write(HARNESS)
REF=r'''
import numpy as np
x=np.load("~/migraphx-grade/X_relu.npy"); np.save("~/migraphx-grade/ref_relu.npy", np.maximum(x.astype(np.float64),0).astype(np.float32))
W=np.load("~/migraphx-grade/W.npy").astype(np.float64); B=np.load("~/migraphx-grade/B.npy").astype(np.float64); xc=np.load("~/migraphx-grade/X_chain.npy").astype(np.float64)
np.save("~/migraphx-grade/ref_chain.npy", np.maximum(xc@W+B,0).astype(np.float32))
print("REFS WRITTEN (FP64 math, stored f32)")
'''
open("~/migraphx-grade/ref.py","w").write(REF)
rc,o=run("~/migraphx-grade-venv/bin/python ~/migraphx-grade/ref.py"); print(o[-300:])
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; /opt/rocm/bin/clang++ -O2 -std=c++17 -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o ~/migraphx-grade/harness ~/migraphx-grade/harness.cpp -L~/migraphx-gfx1010-install/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_onnx -lmigraphx_gpu -lmigraphx -lamdhip64 2>&1 | head -10; ls -la ~/migraphx-grade/harness",timeout=900)
print("HARNESS_BUILD", o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1500:])
rc,o=run("cd ~/migraphx-grade && timeout 300 ~/migraphx-gfx1010-install/bin/migraphx-driver read relu.onnx 2>&1 | head -8; echo DRIVER_RC=$?",timeout=400)
print("DRIVER_READBACK", o[-800:])
print("[done] grade")
print("HOLD",flush=True); time.sleep(15)
