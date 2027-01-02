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
W="~/sweep/rem"; run(f"mkdir -p {W}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("ls /opt/rocm/include/mivisionx/; ls /opt/rocm/include/mivisionx/VX 2>/dev/null | head -5; ls /opt/rocm/include/hipfft/; python3 -c 'import onnx; print(\"ONNX\", onnx.__version__)' 2>&1; python3 -c 'import migraphx; print(\"MIGRAPHX_PY OK\", [x for x in dir(migraphx) if not x.startswith(\"_\")][:20])' 2>&1 | head -3")
out("PROBES "+o[:2000])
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
  vx_rectangle_t rect{0,0,(vx_uint32)Wd,(vx_uint32)Ht}; vx_size strides[2]={(vx_size)Wd,1}; vx_map_id mid;
  unsigned char* ptr=nullptr; vx_status st=vxMapImagePatch(in,&rect,0,VX_READ_AND_WRITE,VX_MEMORY_TYPE_HOST,&mid,(void**)&ptr,nullptr,strides);
  printf("MAP st=%d\n",(int)st); for(int i=0;i<Wd*Ht;i++) ptr[i]=img[i]; vxUnmapImagePatch(in,mid);
  vx_graph g=vxCreateGraph(ctx);
  vx_node n=vxGaussian3x3Node(g,in,outp); printf("NODE %p\n",(void*)n); fflush(stdout);
  st=vxVerifyGraph(g); printf("VERIFY st=%d\n",(int)st); fflush(stdout);
  st=vxProcessGraph(g); printf("PROCESS st=%d\n",(int)st); fflush(stdout);
  st=vxMapImagePatch(outp,&rect,0,VX_READ_ONLY,VX_MEMORY_TYPE_HOST,&mid,(void**)&ptr,nullptr,strides);
  int bad=0; for(int i=0;i<Wd*Ht;i++) if(abs((int)ptr[i]-(int)ref[i])>1) bad++;
  vxUnmapImagePatch(outp,mid);
  printf("OPENVX bad=%d/%d VERDICT %s\n",bad,Wd*Ht,(bad==0?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/vx.cpp","w").write(vx)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
hb("compile vx")
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -I/opt/rocm/include/mivisionx -o {W}/vx {W}/vx.cpp -L/opt/rocm/lib -lopenvx > {W}/vx-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/vx-compile.log | head -5; ls -la {W}/vx 2>&1|head -1", timeout=900)
out("COMPILE vx: "+o[-900:])
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for sub,arch,env in CHIPS:
    hb(f"run vx {arch}")
    rc,o=run(f"timeout 120 {W}/vx '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
    out(f"RUN vx {arch}: {o.strip()[-800:]}")
# MIGraphX via python + onnx if available
hb("migraphx python")
mgx = r'''
import sys
try:
    import migraphx
    print("IMPORT OK")
    import onnx
    from onnx import helper, TensorProto
    import numpy as np
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2,3])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2,3])
    node = helper.make_node("Relu", ["X"], ["Y"])
    g = helper.make_graph([node], "g", [X], [Y])
    m = helper.make_model(g, producer_name="sweep")
    onnx.save(m, "~/sweep/rem/relu.onnx")
    prog = migraphx.parse_onnx("~/sweep/rem/relu.onnx")
    print("PARSE OK", prog.get_parameter_names())
    prog.compile(migraphx.get_target("gpu"))
    print("COMPILE GPU OK")
    x = np.array([[-1.0,2.0,-3.0],[4.0,-5.0,6.0]], dtype=np.float32)
    outp = prog.run({"X": migraphx.argument(x)})
    got = np.array(outp[0])
    ref = np.maximum(x,0)
    print("RUN OK maxerr", float(np.max(np.abs(got-ref))), "VERDICT", "PASS" if np.allclose(got,ref,atol=1e-6) else "FAIL")
except Exception as e:
    print("MIGRAPHX ERR", type(e).__name__, str(e)[:500])
'''
open(f"{W}/mgx.py","w").write(mgx)
for vis,arch,extra in [("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"timeout 300 python3 {W}/mgx.py 2>&1 | tail -6; echo PY_RC=${{PIPESTATUS[0]}}", timeout=360, env=env)
    out(f"MIGRAPHX {arch}: {o.strip()[-1100:]}")
out("[done] sweep-remainder1")
