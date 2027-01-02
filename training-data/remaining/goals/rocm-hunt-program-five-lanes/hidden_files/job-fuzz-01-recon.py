#!/usr/bin/env python3
"""Lane1 job01: recon + harness smoke. Flip step0 running->done.
Checks: versions, device enum (native), 5700 power/control, llvm-mc assembler
acceptance matrix for candidate instructions per arch, and a smoke HIP kernel
(known-good ops: u32 add/mul, f32 fma, f16x2 pk add via half2) name-asserted
per device, graded vs CPU scalar reference. Multi-arch build (B2 lesson)."""
import json, os, subprocess, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-fuzz-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(i,state,note):
    d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
    d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
flip(0,"running","Job hunt-fuzz-01: recon, assembler-acceptance matrix, smoke harness on known-good ops.")
# power check 5700
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}")
    v=o.strip()
    out(f"POWER {fn} control={v}")
    if v!="on":
        rc2,o2=run(f"echo on | sudo tee {p}")
        out(f"POWERSET {fn} rc={rc2} {o2.strip()}")
        rc,o=run(f"cat {p}"); out(f"POWER {fn} after={o.strip()}")
rc,o=run("cat /opt/rocm/.info/version; hipcc --version|head -2; ls /opt/rocm/llvm/bin/llvm-mc /opt/rocm/bin/llvm-mc 2>/dev/null; which llvm-mc; rocm-smi --showproductname 2>/dev/null | head -20")
out("VERSIONS:\n"+o)
# assembler acceptance
MC=None
for c in ["/opt/rocm/llvm/bin/llvm-mc","/opt/rocm/bin/llvm-mc"]:
    if os.path.exists(c): MC=c; break
out("LLVM-MC="+str(MC))
CANDS={
 "v_dot4_i32_i8":"v_dot4_i32_i8 v0, v1, v2, v0",
 "v_dot4_u32_u8":"v_dot4_u32_u8 v0, v1, v2, v0",
 "v_dot4_i32_iu8":"v_dot4_i32_iu8 v0, v1, v2, v0",
 "v_dot2_i32_i16":"v_dot2_i32_i16 v0, v1, v2, v0",
 "v_dot2_u32_u16":"v_dot2_u32_u16 v0, v1, v2, v0",
 "v_dot2_f32_f16":"v_dot2_f32_f16 v0, v1, v2",
 "v_dot8_u32_u4":"v_dot8_u32_u4 v0, v1, v2, v0",
 "v_pk_mad_i32":"v_pk_mad_i32 v0, v1, v2, v3",
 "v_pk_add_i16":"v_pk_add_i16 v0, v1, v2",
 "v_pk_mul_lo_i16":"v_pk_mul_lo_i16 v0, v1, v2",
 "v_pk_add_f16":"v_pk_add_f16 v0, v1, v2",
 "v_pk_mul_f16":"v_pk_mul_f16 v0, v1, v2",
 "v_mul_i32_i24_sdwa":"v_mul_i32_i24 v0, v1, v2 sdwa",
 "v_cvt_pk_fp8_f32":"v_cvt_pk_fp8_f32 v0, v1, v2, v0",
 "v_cvt_pk_bf8_f32":"v_cvt_pk_bf8_f32 v0, v1, v2, v0",
 "v_cvt_f32_fp8":"v_cvt_f32_fp8 v0, v1, v0",
 "v_cvt_pkrtz_f16_f32":"v_cvt_pkrtz_f16_f32 v0, v1, v2",
 "v_cvt_f16_f32":"v_cvt_f16_f32 v0, v1",
 "v_cvt_f32_f16":"v_cvt_f32_f16 v0, v1",
 "v_cvt_f32_bf16":"v_cvt_f32_bf16 v0, v1",
 "v_cvt_bf16_f32":"v_cvt_bf16_f32 v0, v1",
}
if MC:
    for arch in ["gfx1010","gfx1201","gfx1036"]:
        acc=[]
        for name,ins in CANDS.items():
            fn=f"{D}/mc_{arch}.s"
            open(fn,"w").write(ins+"\n")
            extra="+dot1-insts,+dot2-insts,+dot7-insts" if False else ""
            rc,o=run(f"{MC} -triple amdgcn-amd-amdhsa -mcpu={arch} -show-encoding < {fn} 2>&1 | head -2")
            ok = ("encoding" in o) or ("[" in o and "error" not in o.lower())
            # llvm-mc show-encoding prints encoding bytes; error text indicates reject
            if "error" in o.lower(): ok=False
            if ok: acc.append(name)
            out(f"MC {arch} {name}: {'ACCEPT' if ok else 'REJECT'} :: {o.strip().splitlines()[0][:120] if o.strip() else ''}")
        out(f"MC-SUMMARY {arch} accept={acc}")
# smoke harness
SRC=r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
__global__ void smoke(const uint32_t* A,const uint32_t* B,uint32_t* O,float* F,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
 O[i*3+0]=A[i]+B[i];
 O[i*3+1]=A[i]*B[i];
 // packed f16 add: reinterpret halves
 __half2 ha=*(const __half2*)&A[i]; __half2 hb=*(const __half2*)&B[i];
 __half2 hr=__hadd2(ha,hb); uint32_t r; memcpy(&r,&hr,4); O[i*3+2]=r;
 F[i]=(float)(A[i]&0xffff)*1.5f+(float)(B[i]&0xff);
}
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2];
 hipSetDevice(dev); hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
 printf("DEVICE %s arch=%s pci=%d\n",p.name,p.gcnArchName,p.pciBusID);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
 const int N=4096;
 uint32_t *hA=new uint32_t[N],*hB=new uint32_t[N],*hO=new uint32_t[N*3]; float* hF=new float[N];
 uint32_t s=987654321u; auto rnd=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return s;};
 for(int i=0;i<N;i++){hA[i]=rnd();hB[i]=rnd();}
 uint32_t *dA,*dB,*dO; float* dF;
 hipMalloc(&dA,N*4);hipMalloc(&dB,N*4);hipMalloc(&dO,N*12);hipMalloc(&dF,N*4);
 hipMemcpy(dA,hA,N*4,hipMemcpyHostToDevice);hipMemcpy(dB,hB,N*4,hipMemcpyHostToDevice);
 smoke<<<(N+255)/256,256>>>(dA,dB,dO,dF,N); hipDeviceSynchronize();
 auto e=hipGetLastError(); printf("launch err=%s\n",hipGetErrorString(e));
 hipMemcpy(hO,dO,N*12,hipMemcpyDeviceToHost); hipMemcpy(hF,dF,N*4,hipMemcpyDeviceToHost);
 int bad=0;
 for(int i=0;i<N;i++){
   if(hO[i*3+0]!=hA[i]+hB[i]) bad++;
   if(hO[i*3+1]!=hA[i]*hB[i]) bad++;
   __half2 ha=*(const __half2*)&hA[i]; __half2 hb=*(const __half2*)&hB[i];
   float ea=__half2float(ha.x)+__half2float(hb.x); float eb=__half2float(ha.y)+__half2float(hb.y);
   __half2 hr; memcpy(&hr,&hO[i*3+2],4);
   // compare with tolerance 2 ulp f16 via float diff relative to scale (exact hadd2 should match host f16 rounding? host uses float->half)
   __half ca=__float2half(ea), cb=__float2half(eb);
   if(memcmp(&ca,&hr.x,2)!=0 && fabsf(__half2float(hr.x)-ea)>0.002f*(1+fabsf(ea))) bad++;
   if(memcmp(&cb,&hr.y,2)!=0 && fabsf(__half2float(hr.y)-eb)>0.002f*(1+fabsf(eb))) bad++;
   float ef=(float)(hA[i]&0xffff)*1.5f+(float)(hB[i]&0xff);
   if(hF[i]!=ef) bad++;
 }
 printf("SMOKE N=%d BAD=%d %s\n",N,bad,bad==0?"PASS":"FAIL");
 return bad?4:0;
}
'''
open(f"{D}/smoke.cpp","w").write(SRC)
hb("building smoke multi-arch")
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o smoke smoke.cpp 2>&1 | tail -5")
out(o[-1000:]); out(f"build rc={rc} exists={os.path.exists(D+'/smoke')}")
results={}
if os.path.exists(f"{D}/smoke"):
    for dev,want,env in [(0,"9070",{"TENSILE_AUTO_GSU_ALGO":"1"}),(1,"5700",None),(2,"Radeon Graphics",None)]:
        rc,o=run(f"cd {D} && timeout 120 ./smoke {dev} '{want}'",timeout=180,env=env)
        out(f"SMOKE dev{dev} rc={rc}\n{o}")
        results[dev]=("PASS" in o)
out(f"SMOKE-RESULTS {results}")
ok=all(results.get(k) for k in [0,1,2]) if len(results)==3 else False
flip(0,"done" if ok else "failed", f"Job hunt-fuzz-01: harness smoke {'PASS on all 3 devices (u32 add/mul, f16x2 pk add, f32 fma vs CPU scalar)' if ok else 'see job output - smoke not clean on all devices'}; llvm-mc acceptance matrix + versions + 5700 power/control recorded in job output / record.")
out("JOB01 DONE ok="+str(ok))
