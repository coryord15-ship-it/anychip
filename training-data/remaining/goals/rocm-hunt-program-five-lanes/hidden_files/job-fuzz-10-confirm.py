#!/usr/bin/env python3
"""Lane1 job10: confirmation. (a) gfx1201 sudot4 builtin + NEG-modifier asm -
is the signed path reachable and exact? (b) gfx1201 dot4_i8 minimal repro,
independent rerun. (c) gfx1010 whole-kernel dot4 + sdwa repro from the B2
templates on the box (independent rerun of the B2 zeros / SDWA zero-extend
findings). (d) gfx1201 asm cvt_pk_fp8 syntax attempts."""
import glob, json, os, subprocess, sys, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-fuzz-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(i,state,note):
    try:
        d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
    except Exception as e: out("FLIP FAIL "+str(e))
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}")
    if o.strip()!="on": run(f"echo on | sudo tee {p}")
flip(9,"running","Job hunt-fuzz-10: confirmation - sudot4/NEG routes on gfx1201, dot4 minimal repro rerun, gfx1010 whole-kernel dot4+sdwa repro rerun.")
RUNNER_TPL = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
__device__ uint32_t opfn(uint32_t a, uint32_t b, uint32_t c);
__global__ void k(const uint32_t* A,const uint32_t* B,const uint32_t* C,uint32_t* O,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; O[i]=opfn(A[i],B[i],C[i]);
}
__device__ uint32_t opfn(uint32_t a, uint32_t b, uint32_t c){
%%BODY%%
}
int main(int argc,char**argv){
  int dev=atoi(argv[1]); const char* want=argv[2]; const char* dir=argv[3];
  hipSetDevice(dev); hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
  printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName);
  if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
  auto rd=[&](const char* f){ FILE* fp=fopen((std::string(dir)+"/"+f).c_str(),"rb"); fseek(fp,0,SEEK_END); long n=ftell(fp)/4; fseek(fp,0,SEEK_SET); std::vector<uint32_t> v(n); size_t z=fread(v.data(),4,n,fp); (void)z; fclose(fp); return v; };
  auto A=rd("inA.bin"),B=rd("inB.bin"),C=rd("inC.bin"); int n=A.size();
  uint32_t *dA,*dB,*dC,*dO; hipMalloc(&dA,n*4);hipMalloc(&dB,n*4);hipMalloc(&dC,n*4);hipMalloc(&dO,n*4);
  hipMemcpy(dA,A.data(),n*4,hipMemcpyHostToDevice);hipMemcpy(dB,B.data(),n*4,hipMemcpyHostToDevice);hipMemcpy(dC,C.data(),n*4,hipMemcpyHostToDevice);
  k<<<(n+255)/256,256>>>(dA,dB,dC,dO,n); hipDeviceSynchronize();
  auto e=hipGetLastError(); printf("launch err=%s\n",hipGetErrorString(e));
  if(e!=hipSuccess) return 5;
  std::vector<uint32_t> O(n); hipMemcpy(O.data(),dO,n*4,hipMemcpyDeviceToHost);
  FILE* fp=fopen((std::string(dir)+"/out.bin").c_str(),"wb"); fwrite(O.data(),4,n,fp); fclose(fp);
  printf("RAN n=%d\n",n); return 0;
}
"""
def build_and_run(tag, body, arch, dev, want, env=None, timeout=180):
    src = RUNNER_TPL.replace("%%BODY%%", body)
    fn = f"{D}/op_{tag}.cpp"; open(fn,"w").write(src)
    binp = f"{D}/op_{tag}"
    if os.path.exists(binp): os.remove(binp)
    rc,o = run(f"cd {D} && hipcc -O2 --offload-arch={arch} -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -4", timeout=600)
    if not os.path.exists(binp):
        return "compile_fail", (o.strip()[:400] or "no binary")
    rc,o = run(f"cd {D} && timeout {timeout} ./op_{tag} {dev} '{want}' {D}", timeout=timeout+60, env=env)
    if rc==-9: return "hang", o[-300:]
    if rc!=0 or "RAN" not in o: return "run_fail", o[-400:]
    return "ok", o.strip().splitlines()[0] if o.strip() else ""
def dot_cands(A,B,C,sz=8):
    n=32//sz; A64=A.astype(np.uint64); B64=B.astype(np.uint64)
    def ext(v,i,signed):
        x=((v>>np.uint64(sz*i))&np.uint64((1<<sz)-1)).astype(np.int64)
        if signed: x=x-np.where(((x>>(sz-1))&1)==1,1<<sz,0)
        return x
    acc=C.astype(np.int64)-np.where(C>=0x80000000,1<<32,0); out={}
    for nm,(sa,sb) in {"ss":(True,True),"uu":(False,False),"su":(True,False),"us":(False,True)}.items():
        s=np.zeros(A.shape,dtype=np.int64)
        for i in range(n): s=s+ext(A64,i,sa)*ext(B64,i,sb)
        out[nm]=(acc+s).astype(np.uint32)
    return out
# corpus (same seed as dot jobs)
rng=np.random.default_rng(20261214)
N=1<<20
A=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
B=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
C=(rng.integers(-1000,1000,size=N)).astype(np.int32).astype(np.uint32)
A.tofile(f"{D}/inA.bin"); B.tofile(f"{D}/inB.bin"); C.tofile(f"{D}/inC.bin")
ENV12={"TENSILE_AUTO_GSU_ALGO":"1"}
res={}
# (a) sudot4 + neg asm on gfx1201
for tag,body in [
  ("sudot4_builtin",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,b,(int)c,false);'),
  ("dot4_iu8_neg11",'int r=(int)c; asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3 neg:[1,1,0]" : "=v"(r) : "v"((int)a), "v"((int)b), "v"(r)); return (uint32_t)r;'),
  ("dot4_iu8_neg10",'int r=(int)c; asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3 neg:[1,0,0]" : "=v"(r) : "v"((int)a), "v"((int)b), "v"(r)); return (uint32_t)r;'),
]:
    hb("1201 "+tag)
    st,log=build_and_run(f"gfx1201_{tag}", body, "gfx1201", 0, "9070", env=ENV12)
    out(f"CONF {tag} status={st} :: {log[:250]}")
    if st=="ok":
        O=np.fromfile(f"{D}/out.bin",dtype=np.uint32); rr={}
        for nm,exp in dot_cands(A,B,C).items():
            rr[nm]=int(np.count_nonzero(O!=exp))
        out(f"CONF {tag} grades {rr}")
        res[tag]=rr
    else: res[tag]=st
# (b) minimal repro rerun gfx1201 dot4_i8 (existing binary)
cases=[(0x01010101,0x02020202,7),(0x00000000,0xdeadbeef,12345),(0x01020304,0x05060708,1000),(0xff020304,0x05060708,0),(0x80808080,0x7f7f7f7f,0),(0x01010101,0x80808080,-8)]
Am=np.array([c[0] for c in cases],dtype=np.uint32); Bm=np.array([c[1] for c in cases],dtype=np.uint32); Cm=np.array([c[2]&0xffffffff for c in cases],dtype=np.uint32)
Am.tofile(f"{D}/inA.bin"); Bm.tofile(f"{D}/inB.bin"); Cm.tofile(f"{D}/inC.bin")
rc,o=run(f"cd {D} && timeout 120 ./op_gfx1201_dot4_i8 0 '9070' {D}",timeout=180,env=ENV12)
out("MINREPRO run: "+o.strip().replace("\n"," | ")[:300])
if "RAN" in o:
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
    cc=dot_cands(Am,Bm,Cm)
    for i,c in enumerate(cases):
        out(f"MINREPRO i={i} A={c[0]:08x} B={c[1]:08x} C={c[2]} got={int(O[i]) if O[i]<2**31 else int(O[i])-2**32} signed_want={int(cc['ss'][i]) if cc['ss'][i]<2**31 else int(cc['ss'][i])-2**32} unsigned_want={int(cc['uu'][i]) if cc['uu'][i]<2**31 else int(cc['uu'][i])-2**32}")
# (c) gfx1010 whole-kernel repro
hb("gfx1010 whole-kernel repro")
B2D="~/hip-kernel/b2asmk"
for f in ["k_dot4.s","k_sdwa.s"]:
    out(f"B2FILE {f} exists={os.path.exists(B2D+'/'+f)}")
LLVM="/opt/rocm-7.2.4/llvm/bin"
HOST=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
int main(int argc,char**argv){
  hipInit(0); hipSetDevice(1); hipDeviceProp_t p; hipGetDeviceProperties(&p,1);
  printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName);
  if(std::string(p.name).find("5700")==std::string::npos){printf("ABORT\n");return 3;}
  hipModule_t mod; auto e=hipModuleLoad(&mod, argv[1]);
  if(e!=hipSuccess){printf("LOAD FAIL %s\n",hipGetErrorString(e));return 4;}
  hipFunction_t fn; e=hipModuleGetFunction(&fn, mod, argv[2]);
  if(e!=hipSuccess){printf("GETFN FAIL %s\n",hipGetErrorString(e));return 4;}
  const int N=256;
  int32_t A[256],B[256],C[256],O[256];
  for(int i=0;i<N;i++){A[i]=0x01010101;B[i]=0x02020202;C[i]=7;}
  A[1]=0;B[1]=0xdeadbeef;C[1]=12345;
  A[2]=0x01020304;B[2]=0x05060708;C[2]=1000;
  int32_t *dA,*dB,*dC,*dO; hipMalloc(&dA,N*4);hipMalloc(&dB,N*4);hipMalloc(&dC,N*4);hipMalloc(&dO,N*4);
  hipMemcpy(dA,A,N*4,hipMemcpyHostToDevice);hipMemcpy(dB,B,N*4,hipMemcpyHostToDevice);hipMemcpy(dC,C,N*4,hipMemcpyHostToDevice);hipMemset(dO,0xAA,N*4);
  void* args[]={&dA,&dB,&dC,&dO};
  e=hipModuleLaunchKernel(fn,1,1,1,256,1,1,0,0,args,nullptr);
  printf("launch %s\n",hipGetErrorString(e));
  e=hipDeviceSynchronize(); printf("sync %s\n",hipGetErrorString(e));
  hipMemcpy(O,dO,N*4,hipMemcpyDeviceToHost);
  printf("OUT0=%d (dot4 signed want 15 / sdwa-mul want 4) OUT1=%d (passthrough-ish: dot4 want 12345) OUT2=%d (dot4 want 1070 / sdwa want 8)\n",O[0],O[1],O[2]);
  int nz=0; for(int i=0;i<N;i++) if(O[i]!=0) nz++;
  printf("NONZERO %d/256\n",nz);
  return 0;
}
'''
open(f"{D}/wkhost.cpp","w").write(HOST)
rc,o=run(f"hipcc -O2 -o {D}/wkhost {D}/wkhost.cpp 2>&1 | tail -2")
out("WKHOST build rc="+str(rc)+" "+o.strip()[:150])
for kern,mattr in [("k_dot4","-mattr=+wavefrontsize32,+dot1-insts"),("k_sdwa","-mattr=+wavefrontsize32")]:
    if not os.path.exists(f"{B2D}/{kern}.s"): out(f"WK {kern}: template missing, skipped"); continue
    rc,o=run(f"{LLVM}/llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1010 {mattr} -filetype=obj {B2D}/{kern}.s -o {D}/{kern}.o 2>&1 | head -2; {LLVM}/ld.lld -shared -o {D}/{kern}.hsaco {D}/{kern}.o 2>&1 | head -2; ls -la {D}/{kern}.hsaco 2>/dev/null")
    out(f"WK {kern} assemble: {o.strip()[:250]}")
    if os.path.exists(f"{D}/{kern}.hsaco"):
        rc,o=run(f"cd {D} && timeout 120 ./wkhost {D}/{kern}.hsaco {kern}",timeout=180)
        out(f"WK {kern} RUN rc={rc}: "+o.strip().replace("\n"," | ")[:400])
# (d) gfx1201 asm fp8 cvt syntax attempts
for tag,body in [
  ("cvtpk_fp8_a",'unsigned r; asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(r) : "v"(__uint_as_float(a)), "v"(__uint_as_float(b))); return r;'),
  ("cvtpk_fp8_b",'unsigned r=c; asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2, %3" : "=v"(r) : "v"(__uint_as_float(a)), "v"(__uint_as_float(b)), "v"(r)); return r;'),
  ("cvtpk_bf8_a",'unsigned r; asm volatile("v_cvt_pk_bf8_f32 %0, %1, %2" : "=v"(r) : "v"(__uint_as_float(a)), "v"(__uint_as_float(b))); return r;'),
]:
    st,log=build_and_run(f"gfx1201_{tag}", body, "gfx1201", 0, "9070", env=ENV12)
    out(f"CONF {tag} status={st} :: {log[:250]}")
    res[tag]=st
out("CONFIRM SUMMARY "+json.dumps(res,default=str)[:1200])
flip(9,"done","Confirmation done: "+json.dumps(res,default=str)[:800])
out("JOB DONE")
