#!/usr/bin/env python3
"""Lane1 job03: gfx1010 SDWA + packed math fuzz. Same corpus as dot jobs
(seed 20261214). CPU reference in numpy."""
import glob, json, os, subprocess, sys, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-fuzz-phases.json"
IDX=2; DEV=1; WANT="5700"; ARCH="gfx1010"; ENV=None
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
    rc,o=run(f"cat {p}"); v=o.strip()
    if v!="on":
        run(f"echo on | sudo tee {p}"); rc,o=run(f"cat {p}"); v=o.strip()
    out(f"POWER {fn} control={v}")
flip(IDX,"running",f"Job: {ARCH} SDWA variants + packed math fuzz, 1M corpus, CPU grading.")
# canary after previous job segfaults (single-arch launch fault, B2 incident): smoke multi-arch kernel on target first
rc,o=run(f"cd {D} && timeout 120 ./smoke {DEV} '{WANT}'", timeout=180, env=ENV)
out("CANARY "+o.strip().replace(chr(10)," | ")[:300])
RUNNER_TPL = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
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
    rc,o = run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -4", timeout=600)
    if not os.path.exists(binp):
        return "compile_fail", (o.strip()[:400] or "no binary, no error text")
    rc,o = run(f"cd {D} && timeout {timeout} ./op_{tag} {DEV} '{WANT}' {D}", timeout=timeout+60, env=env)
    if rc==-9: return "hang", o[-300:]
    if rc!=0 or "RAN" not in o: return "run_fail", o[-400:]
    return "ok", o.strip().splitlines()[0] if o.strip() else ""

rng=np.random.default_rng(20261214)
N=1<<20
A=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
B=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
C=(rng.integers(-1000,1000,size=N)).astype(np.int32).astype(np.uint32)
A.astype(np.uint32).tofile(f"{D}/inA.bin"); B.astype(np.uint32).tofile(f"{D}/inB.bin"); C.astype(np.uint32).tofile(f"{D}/inC.bin")
A64=A.astype(np.uint64); B64=B.astype(np.uint64)

def halves_u(v): return (v&0xffff).astype(np.uint16), ((v>>16)&0xffff).astype(np.uint16)
def pk_expected(kind):
    alo,ahi=halves_u(A); blo,bhi=halves_u(B)
    if kind=="add16":
        lo=(alo.astype(np.uint32)+blo.astype(np.uint32))&0xffff; hi=(ahi.astype(np.uint32)+bhi.astype(np.uint32))&0xffff
        return (lo|(hi<<16)).astype(np.uint32)
    if kind=="sub16":
        lo=(alo.astype(np.int32)-blo.astype(np.int32))&0xffff; hi=(ahi.astype(np.int32)-bhi.astype(np.int32))&0xffff
        return (lo|(hi<<16)).astype(np.uint32)
    if kind=="mullo16":
        lo=(alo.astype(np.uint32)*blo.astype(np.uint32))&0xffff; hi=(ahi.astype(np.uint32)*bhi.astype(np.uint32))&0xffff
        return (lo|(hi<<16)).astype(np.uint32)
    if kind in ("addf16","mulf16"):
        fa=alo.view(np.float16); fb=blo.view(np.float16); ga=ahi.view(np.float16); gb=bhi.view(np.float16)
        with np.errstate(all="ignore"):
            rlo=(fa+fb) if kind=="addf16" else (fa*fb); rhi=(ga+gb) if kind=="addf16" else (ga*gb)
        return (rlo.view(np.uint16).astype(np.uint32)|(rhi.view(np.uint16).astype(np.uint32)<<16)).astype(np.uint32)
    raise ValueError(kind)
def sdwa_expected(byte,signed):
    def ext(v):
        x=((v>>np.uint64(8*byte))&0xff).astype(np.int64)
        if signed: x=x-np.where(x>=128,256,0)
        return x
    return (ext(A64)*ext(B64)).astype(np.uint32)

summary={}
def do(tag, body, graders):
    hb(f"op {tag}")
    st,log=build_and_run(f"{ARCH}_{tag}", body, env=ENV)
    out(f"OP {tag} status={st} :: {log[:300]}")
    if st!="ok": summary[tag]=st; return
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32); res={}
    for nm,exp in graders.items():
        bad=int(np.count_nonzero(O!=exp.astype(np.uint32))); res[nm]=bad
        out(f"GRADE {tag} cand={nm} bad={bad}/{O.size}")
    summary[tag]=res

do("pk_add_i16", 'unsigned r; asm volatile("v_pk_add_i16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r;', {"wrap_add": pk_expected("add16")})
do("pk_sub_i16", 'unsigned r; asm volatile("v_pk_sub_i16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r;', {"wrap_sub": pk_expected("sub16")})
do("pk_mul_lo_u16", 'unsigned r; asm volatile("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r;', {"mullo": pk_expected("mullo16")})
do("pk_add_f16", 'unsigned r; asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r;', {"f16_rn": pk_expected("addf16")})
do("pk_mul_f16", 'unsigned r; asm volatile("v_pk_mul_f16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r;', {"f16_rn": pk_expected("mulf16")})
do("pk_mad_i32", 'unsigned r; asm volatile("v_pk_mad_i32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c)); return r;', {"na": A})
for byte in range(4):
    do(f"sdwa_mul_b{byte}", f'int r; asm volatile("v_mul_i32_i24_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_{byte} src1_sel:BYTE_{byte}" : "=v"(r) : "v"((int)a), "v"((int)b)); return (uint32_t)r;',
       {"zero_ext": sdwa_expected(byte,False), "sign_ext": sdwa_expected(byte,True)})
do("sdwa_add_b0", 'unsigned r; asm volatile("v_add_u32_sdwa %0, %1, %2 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0" : "=v"(r) : "v"(a), "v"(b)); return r;',
   {"zero_ext": (((A64&0xff)+(B64&0xff))).astype(np.uint32), "sign_ext": None if False else (( (A64&0xff).astype(np.int64)-np.where((A64&0xff)>=128,256,0) + (B64&0xff).astype(np.int64)-np.where((B64&0xff)>=128,256,0))).astype(np.uint32)})
# dot2 f32/f16 with tolerance grading
hb("op dot2_f16")
st,log=build_and_run(f"{ARCH}_dot2_f16", 'float r=c==0xdeadbeef?0:__uint_as_float(c); asm volatile("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r)); return __float_as_uint(r);', env=ENV)
out(f"OP dot2_f16 status={st} :: {log[:300]}")
if st=="ok":
    # NOTE: this op uses C bits as float acc - regenerate expected with C as float bits
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32).view(np.float32)
    alo,ahi=halves_u(A); blo,bhi=halves_u(B)
    fa=alo.view(np.float16).astype(np.float64); fb=blo.view(np.float16).astype(np.float64)
    ga=ahi.view(np.float16).astype(np.float64); gb=bhi.view(np.float16).astype(np.float64)
    acc=C.view(np.float32).astype(np.float64)
    with np.errstate(all="ignore"):
        exp=(fa*fb+ga*gb+acc)
    got=O.astype(np.float64)
    both_nan=np.isnan(exp)&np.isnan(got)
    exact=int(np.count_nonzero((got!=exp)&~both_nan))
    tol=int(np.count_nonzero((np.abs(got-exp)>1e-3*np.maximum(1.0,np.abs(exp)))&~both_nan))
    out(f"GRADE dot2_f16 exact_bad={exact}/{O.size} tol_bad={tol}/{O.size} (C bits as f32 acc corpus - wide range, tol is the bar)")
    summary["dot2_f16"]={"exact_bad":exact,"tol_bad":tol}
else:
    summary["dot2_f16"]=st
out("SUMMARY "+json.dumps(summary,default=str)[:1500])
flip(IDX,"done", f"{ARCH} SDWA+packed done: "+json.dumps(summary,default=str)[:850])
out("JOB DONE")
