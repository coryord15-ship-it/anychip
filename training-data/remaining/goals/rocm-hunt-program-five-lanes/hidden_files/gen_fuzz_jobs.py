#!/usr/bin/env python3
"""Generator for Lane1 fuzz jobs 02-08. Each job is self-contained: it writes
per-op HIP TUs, compiles each separately (multi-arch fatbin, B2 lesson),
runs each binary as a subprocess with its own timeout (hang discipline),
and grades device output in Python (numpy int64 / float64) against candidate
semantics - the CPU is the only anchor."""
import textwrap

COMMON = r'''
import json, os, subprocess, time
import numpy as np
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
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
  auto rd=[&](const char* f){ FILE* fp=fopen((std::string(dir)+"/"+f).c_str(),"rb"); fseek(fp,0,SEEK_END); long n=ftell(fp)/4; fseek(fp,0,SEEK_SET); std::vector<uint32_t> v(n); fread(v.data(),4,n,fp); fclose(fp); return v; };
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

def build_and_run(tag, body, dev, want, env=None, timeout=180):
    """Compile one op TU (multi-arch) and run it on inputs already in D.
    Returns (status, log) status in ok/compile_fail/run_fail/hang."""
    src = RUNNER_TPL.replace("%%BODY%%", body)
    fn = f"{D}/op_{tag}.cpp"; open(fn,"w").write(src)
    binp = f"{D}/op_{tag}"
    if os.path.exists(binp): os.remove(binp)
    rc,o = run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -4", timeout=600)
    if not os.path.exists(binp):
        return "compile_fail", (o.strip()[:400] or "no binary, no error text")
    rc,o = run(f"cd {D} && timeout {timeout} ./op_{tag} {dev} '{want}' {D}", timeout=timeout+60, env=env)
    if rc==-9 or "TIMEOUT" in o: return "hang", o[-300:]
    if rc!=0 or "RAN" not in o: return "run_fail", o[-400:]
    return "ok", o.strip().splitlines()[0] if o.strip() else ""

def grade(tag, cands):
    """cands: dict name->np.uint32 array expected. Prints bad counts."""
    O = np.fromfile(f"{D}/out.bin", dtype=np.uint32)
    res={}
    for name,exp in cands.items():
        bad = int(np.count_nonzero(O != exp.astype(np.uint32)))
        res[name]=bad
        out(f"GRADE {tag} cand={name} bad={bad}/{O.size}")
    return res

def save_inputs(A,B,C):
    A.astype(np.uint32).tofile(f"{D}/inA.bin"); B.astype(np.uint32).tofile(f"{D}/inB.bin"); C.astype(np.uint32).tofile(f"{D}/inC.bin")

def s8(v,i): return ((v>>np.uint64(8*i))&0xff).astype(np.int64) - np.where(((v>>np.uint64(8*i))&0x80)!=0,256,0)
def u8v(v,i): return ((v>>np.uint64(8*i))&0xff).astype(np.int64)
def dot_cands(A,B,C,sz,signedness):
    """sz=8 or 16 or 4; returns dict of candidate expected uint32 arrays."""
    n = 32//sz if sz!=4 else 8
    A64=A.astype(np.uint64); B64=B.astype(np.uint64)
    def ext(v,i,signed):
        x=((v>>np.uint64(sz*i))&np.uint64((1<<sz)-1)).astype(np.int64)
        if signed: x = x - np.where((x>>(sz-1))&1==1, 1<<sz, 0)
        return x
    out={}
    for nm,(sa,sb) in {"ss":(True,True),"uu":(False,False),"su":(True,False),"us":(False,True)}.items():
        acc=C.astype(np.int64) if nm[0]=='s' or True else C.astype(np.uint32).astype(np.int64)
        acc = (C.astype(np.uint32).astype(np.int64) - np.where(C.astype(np.uint32)>=0x80000000, 1<<32, 0))
        s=np.zeros_like(acc)
        for i in range(n): s = s + ext(A64,i,sa)*ext(B64,i,sb)
        out[nm]=(acc+s).astype(np.uint32)
    return out
'''

def job_file(fname, header, body):
    with open(fname,"w") as f:
        f.write(header + COMMON + body)

HDR = "#!/usr/bin/env python3\n"
