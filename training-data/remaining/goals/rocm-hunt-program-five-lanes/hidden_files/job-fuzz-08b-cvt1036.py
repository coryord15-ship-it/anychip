#!/usr/bin/env python3
"""Lane1 job08b: gfx1036 cvt+pk subset, masked conversion ops fuzz (FP16/BF16/FP8 attempts, rounding
modes). CPU reference in numpy; NaN-involved mismatches counted separately."""
import glob, json, os, subprocess, sys, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-fuzz-phases.json"
IDX=7; DEV=0; WANT="Radeon"; ARCH="gfx1036"; ENV={"HIP_VISIBLE_DEVICES":"2","HSA_OVERRIDE_GFX_VERSION":"10.3.6"}; MULTI=False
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
flip(IDX,"running",f"Job: {ARCH} conversion fuzz (f16 rn/rz, bf16 rn/rz, pkrtz, fp8 attempts), 1M floats, CPU grading, NaN split.")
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
ARCHFLAGS = "--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036" if MULTI else f"--offload-arch={ARCH}"
def build_and_run(tag, body, env=None, timeout=180):
    src = RUNNER_TPL.replace("%%BODY%%", body)
    fn = f"{D}/op_{tag}.cpp"; open(fn,"w").write(src)
    binp = f"{D}/op_{tag}"
    if os.path.exists(binp): os.remove(binp)
    rc,o = run(f"cd {D} && hipcc -O2 {ARCHFLAGS} -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -4", timeout=600)
    if not os.path.exists(binp):
        return "compile_fail", (o.strip()[:400] or "no binary, no error text")
    rc,o = run(f"cd {D} && timeout {timeout} ./op_{tag} {DEV} '{WANT}' {D}", timeout=timeout+60, env=env)
    if rc==-9: return "hang", o[-300:]
    if rc!=0 or "RAN" not in o: return "run_fail", o[-400:]
    return "ok", o.strip().splitlines()[0] if o.strip() else ""

# corpus: floats across scales
rng=np.random.default_rng(777)
N=1<<20
base=rng.standard_normal(N).astype(np.float32)
scales=(2.0**rng.integers(-30,20,size=N)).astype(np.float32)
F=(base*scales).astype(np.float32)
A=F.view(np.uint32).copy()
B=(rng.standard_normal(N)*100).astype(np.float32).view(np.uint32)
C=np.zeros(N,dtype=np.uint32)
A.astype(np.uint32).tofile(f"{D}/inA.bin"); B.astype(np.uint32).tofile(f"{D}/inB.bin"); C.astype(np.uint32).tofile(f"{D}/inC.bin")
Ff=F.astype(np.float64)

def f16_rn(x): return x.astype(np.float16)
def f16_rz(x):
    y=x.astype(np.float16).astype(np.float64)
    over=np.abs(y)>np.abs(x)
    bits=x.astype(np.float16).view(np.uint16).astype(np.int32)
    bits=np.where(over, bits-1, bits)
    return bits.astype(np.uint16).view(np.float16)
def isnan16(bits16): return ((bits16&0x7c00)==0x7c00)&((bits16&0x03ff)!=0)

summary={}
def do(tag, body, expected_fn, nan_mask_fn=None):
    hb(f"op {tag}")
    st,log=build_and_run(f"{ARCH}_{tag}", body, env=ENV)
    out(f"OP {tag} status={st} :: {log[:300]}")
    if st!="ok": summary[tag]=st; return
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
    exp=expected_fn(O)
    badmask = O!=exp
    bad=int(np.count_nonzero(badmask))
    res={"bad":bad}
    if nan_mask_fn is not None:
        nm=nan_mask_fn(exp,O)
        res["bad_nonan"]=int(np.count_nonzero(badmask&~nm)); res["bad_nan"]=int(np.count_nonzero(badmask&nm))
    out(f"GRADE {tag} {res} /{O.size}")
    idx=np.nonzero(badmask)[0]
    if len(idx):
        i=int(idx[0]); out(f"FIRSTBAD {tag} i={i} A={A[i]:08x}({F[i]}) got={O[i]:08x} want={exp[i]:08x}")
    summary[tag]=res

F16NAN = lambda exp,O: isnan16(exp.astype(np.uint16)) | isnan16(O.astype(np.uint16))
do("cvt_f16_rn", 'return (uint32_t)__half_as_ushort(__float2half_rn(__uint_as_float(a)));',
   lambda O: F.astype(np.float16).view(np.uint16).astype(np.uint32), F16NAN)
do("cvt_f16_rz", 'return (uint32_t)__half_as_ushort(__float2half_rz(__uint_as_float(a)));',
   lambda O: f16_rz(F).view(np.uint16).astype(np.uint32), F16NAN)
do("cvt_f32_f16", 'return __float_as_uint(__half2float(__ushort_as_half((unsigned short)(a&0xffff))));',
   lambda O: (A&0xffff).astype(np.uint16).view(np.float16).astype(np.float32).view(np.uint32),
   lambda exp,O: isnan16((A&0xffff).astype(np.uint16)))
do("cvt_bf16_rn", 'return (uint32_t)__bfloat16_as_ushort(__hip_bfloat16(__uint_as_float(a))) << 16;',
   lambda O: (((A.astype(np.uint64)+0x7fff+((A>>16)&1))>>16)<<16).astype(np.uint32))
do("cvt_bf16_rz", 'return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rz(__uint_as_float(a))) << 16;',
   lambda O: (A & 0xffff0000).astype(np.uint32))
do("cvt_f32_bf16", 'return __float_as_uint(__bfloat162float(__ushort_as_bfloat16((unsigned short)(a>>16))));',
   lambda O: (A & 0xffff0000).astype(np.uint32))
do("cvt_pkrtz", 'unsigned r; asm volatile("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(__uint_as_float(a)), "v"(__uint_as_float(b))); return r;',
   lambda O: (f16_rz(F).view(np.uint16).astype(np.uint32) | (f16_rz(B.view(np.float32)).view(np.uint16).astype(np.uint32)<<16)),
   lambda exp,O: isnan16(exp.astype(np.uint16))|isnan16((exp>>16).astype(np.uint16))|isnan16(O.astype(np.uint16))|isnan16((O>>16).astype(np.uint16)))
# FP8 via hip_fp8 types (e4m3 / e5m2), low byte of output
def fp8_table(ebits,mbits):
    bias=(1<<(ebits-1))-1; codes=np.arange(256)
    sign=((codes>>7)&1).astype(np.float64); e=((codes>>mbits)&((1<<ebits)-1)).astype(np.int64); m=(codes&((1<<mbits)-1)).astype(np.float64)
    val=np.where(e==0, m/(1<<mbits)*(2.0**(1-bias)), (1+m/(1<<mbits))*(2.0**(e-bias)))
    if ebits==5: val=np.where(e==31, np.where(m==0, np.inf, np.nan), val)
    else: val=np.where((e==15)&(m==(1<<mbits)-1), np.nan, val)
    return np.where(sign>0,-val,val), codes
def fp8_rn(x, ebits, mbits):
    vals,codes=fp8_table(ebits,mbits)
    pos=vals[0:128]; # codes 0..127 positive incl nan at end for e4m3
    finite=np.isfinite(pos)
    out=np.zeros(x.shape,dtype=np.uint32)
    ax=np.abs(x)
    # nearest by searchsorted on finite positive values
    fv=pos[finite]; fc=codes[0:128][finite]
    idx=np.searchsorted(fv, ax)
    idx=np.clip(idx,1,len(fv)-1)
    lo=fc[idx-1]; hi=fc[idx]
    dlo=ax-fv[idx-1]; dhi=fv[idx]-ax
    pick=np.where(dhi<dlo, hi, np.where(dlo<dhi, lo, np.where(hi%2==0, hi, lo)))
    pick=np.where(ax>fv[-1], fc[-1], pick)
    nanmask=np.isnan(x)
    if ebits==4: pick=np.where(nanmask, 0x7f, pick)
    else: pick=np.where(nanmask, 0x7f, pick)  # canonical quiet nan code (payload may vary; counted via nan split)
    sign=np.where(x<0,0x80,0)
    # negative zero / sign of zero: keep sign
    sign=np.where((x==0)&(np.signbit(x)),0x80,sign)
    return (pick|sign).astype(np.uint32)
do("cvt_fp8_e4m3", 'return (uint32_t)(unsigned char)__hip_fp8_e4m3(__uint_as_float(a)).__x;',
   lambda O: fp8_rn(Ff,4,3), lambda exp,O: np.isnan(Ff))
do("cvt_fp8_e5m2", 'return (uint32_t)(unsigned char)__hip_fp8_e5m2(__uint_as_float(a)).__x;',
   lambda O: fp8_rn(Ff,5,2), lambda exp,O: np.isnan(Ff))
do("cvt_f32_fp8e4m3", '{ __hip_fp8_e4m3 v; v.__x=(unsigned char)(a&0xff); return __float_as_uint((float)v); }',
   lambda O: fp8_table(4,3)[0][(A&0xff).astype(int)].astype(np.float32).view(np.uint32),
   lambda exp,O: np.isnan(fp8_table(4,3)[0][(A&0xff).astype(int)]))
out("SUMMARY "+json.dumps(summary,default=str)[:1500])
flip(IDX,"done", f"{ARCH} conversions done: "+json.dumps(summary,default=str)[:850])
out("JOB DONE")
