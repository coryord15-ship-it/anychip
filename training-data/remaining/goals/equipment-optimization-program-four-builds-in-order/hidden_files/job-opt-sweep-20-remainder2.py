#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/rem"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("grep -n 'vxCopyImagePatch' /opt/rocm/include/mivisionx/VX/vx_api.h | head -3; grep -n 'fftwf_plan_dft_1d\\|fftw_plan_dft_1d' /opt/rocm/include/hipfft/hipfftw.h | head -3; grep -n 'typedef.*fftwf_complex\\|fftwf_execute' /opt/rocm/include/hipfft/hipfftw.h | head -4")
out("PROBE "+o[:1500])
DEVSEL=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
static int pick(const char* sub, const char* archsub){
  int n=0; hipGetDeviceCount(&n);
  for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.name,sub) && strstr(p.gcnArchName,archsub)){ printf("DEVICE %s arch=%s ordinal=%d\n",p.name,p.gcnArchName,i); fflush(stdout); hipSetDevice(i); return i; } }
  printf("DEVICE_NOT_FOUND sub=%s arch=%s count=%d\n",sub,archsub,n); return -1; }
'''
vx = DEVSEL + r'''
#include <VX/vx.h>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int Wd=16,Ht=16;
  std::vector<unsigned char> img(Wd*Ht), ref(Wd*Ht,0);
  for(int i=0;i<Wd*Ht;i++) img[i]=(unsigned char)((i*29)%251);
  const int K[3][3]={{1,2,1},{2,4,2},{1,2,1}};
  for(int y=0;y<Ht;y++) for(int x=0;x<Wd;x++){ if(x==0||y==0||x==Wd-1||y==Ht-1){ ref[y*Wd+x]=img[y*Wd+x]; continue;} int s=0; for(int dy=-1;dy<=1;dy++) for(int dx=-1;dx<=1;dx++) s+=K[dy+1][dx+1]*img[(y+dy)*Wd+(x+dx)]; ref[y*Wd+x]=(unsigned char)(s/16); }
  vx_context ctx=vxCreateContext(); printf("CTX %p\n",(void*)ctx); fflush(stdout);
  vx_image in=vxCreateImage(ctx,Wd,Ht,VX_DF_IMAGE_U8);
  vx_image outp=vxCreateImage(ctx,Wd,Ht,VX_DF_IMAGE_U8);
  vx_rectangle_t rect{0,0,(vx_uint32)Wd,(vx_uint32)Ht};
  vx_imagepatch_addressing_t addr{}; addr.dim_x=Wd; addr.dim_y=Ht; addr.stride_x=1; addr.stride_y=Wd;
  vx_status st=vxCopyImagePatch(in,&rect,0,&addr,img.data(),VX_WRITE_ONLY,VX_MEMORY_TYPE_HOST);
  printf("COPYIN st=%d\n",(int)st); fflush(stdout);
  vx_graph g=vxCreateGraph(ctx);
  vx_node n=vxGaussian3x3Node(g,in,outp); printf("NODE %p\n",(void*)n); fflush(stdout);
  st=vxVerifyGraph(g); printf("VERIFY st=%d\n",(int)st); fflush(stdout);
  st=vxProcessGraph(g); printf("PROCESS st=%d\n",(int)st); fflush(stdout);
  std::vector<unsigned char> got(Wd*Ht,0);
  st=vxCopyImagePatch(outp,&rect,0,&addr,got.data(),VX_READ_ONLY,VX_MEMORY_TYPE_HOST);
  printf("COPYOUT st=%d\n",(int)st);
  int bad=0; for(int i=0;i<Wd*Ht;i++) if(abs((int)got[i]-(int)ref[i])>1) bad++;
  printf("OPENVX bad=%d/%d VERDICT %s\n",bad,Wd*Ht,(bad==0?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/vx.cpp","w").write(vx)
fw = DEVSEL + r'''
#include <hipfft/hipfftw.h>
#include <vector>
#include <complex>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=128; std::vector<std::complex<float>> in(N), ref(N);
  for(int i=0;i<N;i++) in[i]={sinf(i*0.5f), cosf(i*0.2f)};
  for(int k=0;k<N;k++){ std::complex<double> s=0; for(int n=0;n<N;n++){ double a=-2*M_PI*k*n/N; s+=std::complex<double>(in[n].real(),in[n].imag())*std::complex<double>(cos(a),sin(a)); } ref[k]={(float)s.real(),(float)s.imag()}; }
  std::vector<std::complex<float>> buf=in;
  fftwf_plan p=fftwf_plan_dft_1d(N,(fftwf_complex*)buf.data(),(fftwf_complex*)buf.data(),FFTW_FORWARD,FFTW_ESTIMATE);
  printf("PLAN %p\n",(void*)p); fflush(stdout);
  fftwf_execute(p);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  double mx=0,mr=0; for(int i=0;i<N;i++){ mx=fmax(mx,(double)std::abs(buf[i]-ref[i])); mr=fmax(mr,(double)std::abs(ref[i])); }
  printf("HIPFFTW maxerr=%.3e rel=%.3e VERDICT %s\n",mx,mx/mr,(mx/mr<1e-4?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/fw.cpp","w").write(fw)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
for name,libs in [("vx","-L/opt/rocm/lib -lopenvx"),("fw","-L/opt/rocm/lib -lhipfftw -lhipfft -lrocfft")]:
    hb(f"compile {name}")
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -I/opt/rocm/include/mivisionx -o {W}/{name} {W}/{name}.cpp {libs} > {W}/{name}-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/{name}-compile.log | head -5; ls -la {W}/{name} 2>&1|head -1", timeout=900)
    out(f"COMPILE {name}: {o[-900:]}")
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name in ["vx","fw"]:
    for sub,arch,env in CHIPS:
        hb(f"run {name} {arch}")
        rc,o=run(f"timeout 120 {W}/{name} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
        out(f"RUN {name} {arch}: {o.strip()[-800:]}")
# migraphx module API attempt
mgx2=r'''
import migraphx, numpy as np
print("module methods:", [x for x in dir(migraphx.module) if not x.startswith("_")][:30])
print("program methods:", [x for x in dir(migraphx.program) if not x.startswith("_")][:30])
print("shape methods:", [x for x in dir(migraphx.shape) if not x.startswith("_")][:20])
try:
    m = migraphx.module()
    shp = migraphx.shape(type="float_type", lens=[2,3])
    x = m.add_parameter("X", shp)
    r = m.add_instruction(migraphx.op("relu"), [x])
    m.add_return([r])
    prog = migraphx.program(m)
    print("BUILT", prog.get_parameter_names())
    prog.compile(migraphx.get_target("gpu"))
    print("COMPILE GPU OK")
    xv = np.array([[-1.0,2.0,-3.0],[4.0,-5.0,6.0]], dtype=np.float32)
    outp = prog.run({"X": migraphx.argument(xv)})
    got = np.array(outp[0]); ref = np.maximum(xv,0)
    print("RUN maxerr", float(np.max(np.abs(got-ref))), "VERDICT", "PASS" if np.allclose(got,ref,atol=1e-6) else "FAIL")
except Exception as e:
    print("MGX2 ERR", type(e).__name__, str(e)[:400])
'''
open(f"{W}/mgx2.py","w").write(mgx2)
for vis,arch,extra in [("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"timeout 300 python3 {W}/mgx2.py 2>&1 | tail -8", timeout=360, env=env)
    out(f"MIGRAPHX2 {arch}: {o.strip()[-1300:]}")
out("[done] sweep-remainder2")
