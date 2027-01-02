#!/usr/bin/env python3
"""Lane1 job10b: (a) sudot4 builtin signature hunt on gfx1201 (6-arg forms),
graded vs ss/su candidates. (b) grade the compiled v_cvt_pk_fp8_f32 /
v_cvt_pk_bf8_f32 asm ops (job10) against the table-based CPU FP8 reference
on the conversion corpus."""
import glob, json, os, subprocess, sys, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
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
def build_and_run(tag, body, env=None, timeout=180):
    src = RUNNER_TPL.replace("%%BODY%%", body)
    fn = f"{D}/op_{tag}.cpp"; open(fn,"w").write(src)
    binp = f"{D}/op_{tag}"
    if os.path.exists(binp): os.remove(binp)
    rc,o = run(f"cd {D} && hipcc -O2 --offload-arch=gfx1201 -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -4", timeout=600)
    if not os.path.exists(binp):
        return "compile_fail", (o.strip()[:400] or "no binary")
    rc,o = run(f"cd {D} && timeout {timeout} ./op_{tag} 0 '9070' {D}", timeout=timeout+60, env=env)
    if rc==-9: return "hang", o[-300:]
    if rc!=0 or "RAN" not in o: return "run_fail", o[-400:]
    return "ok", ""
def dot_cands(A,B,C):
    A64=A.astype(np.uint64); B64=B.astype(np.uint64)
    def ext(v,i,signed):
        x=((v>>np.uint64(8*i))&0xff).astype(np.int64)
        if signed: x=x-np.where(x>=128,256,0)
        return x
    acc=C.astype(np.int64)-np.where(C>=0x80000000,1<<32,0); out={}
    for nm,(sa,sb) in {"ss":(True,True),"uu":(False,False),"su":(True,False),"us":(False,True)}.items():
        s=np.zeros(A.shape,dtype=np.int64)
        for i in range(4): s=s+ext(A64,i,sa)*ext(B64,i,sb)
        out[nm]=(acc+s).astype(np.uint32)
    return out
ENV={"TENSILE_AUTO_GSU_ALGO":"1"}
rng=np.random.default_rng(20261214)
N=1<<20
A=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
B=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
C=(rng.integers(-1000,1000,size=N)).astype(np.int32).astype(np.uint32)
A.tofile(f"{D}/inA.bin"); B.tofile(f"{D}/inB.bin"); C.tofile(f"{D}/inC.bin")
cands=dot_cands(A,B,C)
for tag,body in [
  ("sudot4_6a",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,b,(int)c,false,false,false);'),
  ("sudot4_6b",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,b,(int)c,false,true,true);'),
  ("sudot4_6c",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,b,(int)c,false,true,false);'),
  ("sudot4_6d",'return (uint32_t)__builtin_amdgcn_sudot4(a,(int)b,(int)c,false,false,true);'),
]:
    st,log=build_and_run(f"gfx1201_{tag}", body, env=ENV)
    out(f"SUDOT {tag} status={st} :: {log[:250]}")
    if st=="ok":
        O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
        out(f"SUDOT {tag} grades "+str({nm:int(np.count_nonzero(O!=exp)) for nm,exp in cands.items()}))
# grade pk fp8 asm ops on conversion corpus
rng2=np.random.default_rng(777)
F=(rng2.standard_normal(N)*(2.0**rng2.integers(-30,20,size=N))).astype(np.float32)
Bf=(rng2.standard_normal(N)*100).astype(np.float32)
F.view(np.uint32).tofile(f"{D}/inA.bin"); Bf.view(np.uint32).tofile(f"{D}/inB.bin"); np.zeros(N,dtype=np.uint32).tofile(f"{D}/inC.bin")
def fp8_table(ebits,mbits):
    bias=(1<<(ebits-1))-1; codes=np.arange(256)
    sign=((codes>>7)&1).astype(np.float64); e=((codes>>mbits)&((1<<ebits)-1)).astype(np.int64); m=(codes&((1<<mbits)-1)).astype(np.float64)
    val=np.where(e==0, m/(1<<mbits)*(2.0**(1-bias)), (1+m/(1<<mbits))*(2.0**(e-bias)))
    if ebits==5: val=np.where(e==31, np.where(m==0, np.inf, np.nan), val)
    else: val=np.where((e==15)&(m==(1<<mbits)-1), np.nan, val)
    return np.where(sign>0,-val,val), codes
def fp8_rn(x, ebits, mbits):
    vals,codes=fp8_table(ebits,mbits); pos=vals[0:128]; finite=np.isfinite(pos)
    fv=pos[finite]; fc=codes[0:128][finite]; ax=np.abs(x)
    idx=np.clip(np.searchsorted(fv,ax),1,len(fv)-1)
    lo=fc[idx-1]; hi=fc[idx]; dlo=ax-fv[idx-1]; dhi=fv[idx]-ax
    pick=np.where(dhi<dlo,hi,np.where(dlo<dhi,lo,np.where(hi%2==0,hi,lo)))
    pick=np.where(ax>fv[-1],fc[-1],pick)
    pick=np.where(np.isnan(x),0x7f,pick)
    sign=np.where((x<0)|((x==0)&np.signbit(x)),0x80,0)
    return (pick|sign).astype(np.uint32)
for tag,eb,mb in [("cvtpk_fp8_a",4,3),("cvtpk_bf8_a",5,2)]:
    binp=f"{D}/op_gfx1201_{tag}"
    if not os.path.exists(binp): out(f"PKFP8 {tag}: no binary"); continue
    rc,o=run(f"cd {D} && timeout 120 ./op_gfx1201_{tag} 0 '9070' {D}",timeout=180,env=ENV)
    if "RAN" not in o: out(f"PKFP8 {tag}: run fail {o[-200:]}"); continue
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
    ea=fp8_rn(F.astype(np.float64),eb,mb); eb2=fp8_rn(Bf.astype(np.float64),eb,mb)
    exp_lo=(ea|(eb2<<8))&0xffff
    got_lo=O&0xffff
    bad=np.count_nonzero(got_lo!=exp_lo)
    nanm=np.isnan(F)|np.isnan(Bf)
    out(f"PKFP8 {tag} low16 bad={int(bad)}/{N} bad_nonan={int(np.count_nonzero((got_lo!=exp_lo)&~nanm))}")
out("JOB10B DONE")
