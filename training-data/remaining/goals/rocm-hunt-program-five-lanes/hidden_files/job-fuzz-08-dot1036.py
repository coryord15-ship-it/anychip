#!/usr/bin/env python3
"""Lane1 job08: gfx1036 dot subset, masked HIP_VISIBLE_DEVICES=2, HSA_OVERRIDE 10.3.6 v_dot family fuzz. Per-op TUs, subprocess timeouts,
CPU (numpy int64) candidate-semantics grading: ss/uu/su/us."""
import glob, json, os, subprocess, sys, time
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0, _p)
import numpy as np
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-fuzz-phases.json"
IDX=7; DEV=0; WANT="Radeon"; ARCH="gfx1036"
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
# 5700 power re-check
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); v=o.strip()
    if v!="on":
        run(f"echo on | sudo tee {p}"); rc,o=run(f"cat {p}"); v=o.strip()
    out(f"POWER {fn} control={v}")
flip(IDX,"running",f"Job hunt-fuzz-08: {ARCH} v_dot family, per-op builds, 1M random + directed sign matrix, CPU candidate grading.")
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
    rc,o = run(f"cd {D} && hipcc -O2 --offload-arch={ARCH} -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -4", timeout=600)
    if not os.path.exists(binp):
        return "compile_fail", (o.strip()[:400] or "no binary, no error text")
    rc,o = run(f"cd {D} && timeout {timeout} ./op_{tag} {DEV} '{WANT}' {D}", timeout=timeout+60, env=env)
    if rc==-9: return "hang", o[-300:]
    if rc!=0 or "RAN" not in o: return "run_fail", o[-400:]
    return "ok", o.strip().splitlines()[0] if o.strip() else ""
def grade(tag, cands):
    O = np.fromfile(f"{D}/out.bin", dtype=np.uint32)
    res={}
    for name,exp in cands.items():
        bad = int(np.count_nonzero(O != exp.astype(np.uint32)))
        res[name]=bad
        out(f"GRADE {tag} cand={name} bad={bad}/{O.size}")
    # first mismatch vs first candidate
    k0=list(cands.keys())[0]; exp=cands[k0].astype(np.uint32)
    idx=np.nonzero(O!=exp)[0]
    if len(idx): 
        i=int(idx[0]); out(f"FIRSTBAD {tag} vs {k0}: i={i} A={A[i]:08x} B={B[i]:08x} C={C[i]:08x} got={O[i]:08x} want={exp[i]:08x}")
    return res
def dot_cands(A,B,C,sz):
    n = 32//sz
    A64=A.astype(np.uint64); B64=B.astype(np.uint64)
    def ext(v,i,signed):
        x=((v>>np.uint64(sz*i))&np.uint64((1<<sz)-1)).astype(np.int64)
        if signed: x = x - np.where(((x>>(sz-1))&1)==1, 1<<sz, 0)
        return x
    acc = C.astype(np.int64) - np.where(C>=0x80000000, 1<<32, 0)
    out={}
    for nm,(sa,sb) in {"ss":(True,True),"uu":(False,False),"su":(True,False),"us":(False,True)}.items():
        s=np.zeros(A.shape,dtype=np.int64)
        for i in range(n): s = s + ext(A64,i,sa)*ext(B64,i,sb)
        out[nm]=(acc+s).astype(np.uint32)
    return out

rng=np.random.default_rng(20261214)
N=1<<20
A=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
B=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
C=(rng.integers(-1000,1000,size=N)).astype(np.int32).astype(np.uint32)
# directed sign matrix: A/B all four lanes = byte v1/v2 over V x V, plus single-lane extremes
V=[0,1,2,127,128,129,200,255]
k=0
for v1 in V:
    for v2 in V:
        for rep in range(16):
            A[k]=np.uint32(v1*0x01010101); B[k]=np.uint32(v2*0x01010101); C[k]=np.uint32((rep-8)&0xffffffff); k+=1
for pos in range(4):
    for v1 in V:
        for v2 in V:
            A[k]=np.uint32(0x01010101); B[k]=np.uint32(0x01010101)
            A[k]=np.uint32(int(A[k]) & ~(0xff<<(8*pos)) | (v1<<(8*pos))); B[k]=np.uint32(int(B[k]) & ~(0xff<<(8*pos)) | (v2<<(8*pos))); C[k]=0; k+=1
out(f"directed entries={k}")
A.astype(np.uint32).tofile(f"{D}/inA.bin"); B.astype(np.uint32).tofile(f"{D}/inB.bin"); C.astype(np.uint32).tofile(f"{D}/inC.bin")

OPS=[
 ("dot4_i8", 8, 'int r=(int)c; asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"((int)a), "v"((int)b), "v"(r)); return (uint32_t)r;'),
 ("dot4_u8", 8, 'unsigned r=c; asm volatile("v_dot4_u32_u8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r)); return r;'),
 ("dot4_iu8",8, 'int r=(int)c; asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3" : "=v"(r) : "v"((int)a), "v"((int)b), "v"(r)); return (uint32_t)r;'),
 ("dot2_i16",16,'int r=(int)c; asm volatile("v_dot2_i32_i16 %0, %1, %2, %3" : "=v"(r) : "v"((int)a), "v"((int)b), "v"(r)); return (uint32_t)r;'),
 ("dot2_u16",16,'unsigned r=c; asm volatile("v_dot2_u32_u16 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r)); return r;'),
 ("dot8_u4", 4, 'unsigned r=c; asm volatile("v_dot8_u32_u4 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r)); return r;'),
 ("sdot4_builtin",8,'return (uint32_t)__builtin_amdgcn_sdot4((int)a,(int)b,(int)c,false);'),
 ("udot4_builtin",8,'return (uint32_t)__builtin_amdgcn_udot4(a,b,c,false);'),
]
summary={}
for tag,sz,body in OPS:
    hb(f"op {tag}")
    st,log=build_and_run(f"{ARCH}_{tag}", body, env={"HIP_VISIBLE_DEVICES":"2","HSA_OVERRIDE_GFX_VERSION":"10.3.6"})
    out(f"OP {tag} status={st} :: {log[:300]}")
    if st=="ok":
        summary[tag]=grade(tag, dot_cands(A,B,C,sz))
    else:
        summary[tag]=st
out("SUMMARY "+json.dumps({k:(v if isinstance(v,str) else v) for k,v in summary.items()},default=str)[:1500])
flip(IDX,"running", f"{ARCH} v_dot subset done (masked dev2, HSA_OVERRIDE=10.3.6 own-process); conversion subset next in job08b. Results: "+json.dumps(summary,default=str)[:400]+" || dot: "+f"{ARCH} v_dot fuzz done (1M random + directed sign matrix): " + "; ".join(f"{k}={('status:'+v) if isinstance(v,str) else ','.join(f'{c}:{b}' for c,b in v.items())}" for k,v in summary.items())[:900])
out("JOB DONE")
