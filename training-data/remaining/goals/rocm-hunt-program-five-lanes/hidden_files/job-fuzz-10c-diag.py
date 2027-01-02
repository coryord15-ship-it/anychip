#!/usr/bin/env python3
"""Lane1 job10c: (a) sudot4 with integer-immediate extra args.
(b) cvt_pk_fp8_f32 mapping diagnosis: rerun binary on conversion corpus,
test candidate mappings (rn/rz x byte orders) in one pass."""
import glob, os, subprocess, sys, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"; os.makedirs(D,exist_ok=True)
def out(s=""): print(s,flush=True)
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
RUNNER_TPL=open(f"{D}/op_gfx1201_sudot4_6a.cpp").read().split("%%BODY%%")[0] if False else None
# rebuild runner template from job10b file pattern: reuse op cpp of cvtpk (has body) - simpler: read an existing op cpp and swap body
tmpl=open(f"{D}/op_gfx1201_cvtpk_fp8_a.cpp").read()
import re
def make_op(tag, body):
    s=re.sub(r"__device__ uint32_t opfn\(uint32_t a, uint32_t b, uint32_t c\)\{.*?\n\}", "__device__ uint32_t opfn(uint32_t a, uint32_t b, uint32_t c){\n"+body+"\n}", tmpl, flags=re.S)
    open(f"{D}/op_{tag}.cpp","w").write(s)
    binp=f"{D}/op_{tag}"
    if os.path.exists(binp): os.remove(binp)
    rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1201 -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -3",timeout=600)
    return os.path.exists(binp), o.strip()[:250]
ENV={"TENSILE_AUTO_GSU_ALGO":"1"}
def runbin(tag):
    rc,o=run(f"cd {D} && timeout 120 ./op_{tag} 0 '9070' {D}",timeout=180,env=ENV)
    return "RAN" in o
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
rng=np.random.default_rng(20261214)
N=1<<20
A=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
B=rng.integers(0,2**32,size=N,dtype=np.uint64).astype(np.uint32)
C=(rng.integers(-1000,1000,size=N)).astype(np.int32).astype(np.uint32)
A.tofile(f"{D}/inA.bin"); B.tofile(f"{D}/inB.bin"); C.tofile(f"{D}/inC.bin")
cands=dot_cands(A,B,C)
for tag,body in [
  ("sudot4_i1",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,(int)b,(int)c,1,1,false);'),
  ("sudot4_i2",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,(int)b,(int)c,1,0,false);'),
  ("sudot4_i3",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,(int)b,(int)c,0,0,false);'),
  ("sudot4_i4",'return (uint32_t)__builtin_amdgcn_sudot4((int)a,b,(int)c,3,false);'),
]:
    ok,log=make_op(f"gfx1201_{tag}", body)
    out(f"SUDOT {tag} built={ok} :: {log[:200]}")
    if ok and runbin(f"gfx1201_{tag}"):
        O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
        out(f"SUDOT {tag} grades "+str({nm:int(np.count_nonzero(O!=exp)) for nm,exp in cands.items()}))
# fp8 diagnosis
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
def fp8_cvt(x, ebits, mbits, mode):
    vals,codes=fp8_table(ebits,mbits); pos=vals[0:128]; finite=np.isfinite(pos)
    fv=pos[finite]; fc=codes[0:128][finite]; ax=np.abs(x)
    idx=np.clip(np.searchsorted(fv,ax),1,len(fv)-1)
    lo=fc[idx-1]; hi=fc[idx]; dlo=ax-fv[idx-1]; dhi=fv[idx]-ax
    if mode=="rn": pick=np.where(dhi<dlo,hi,np.where(dlo<dhi,lo,np.where(hi%2==0,hi,lo)))
    else: pick=lo
    pick=np.where(ax>fv[-1],fc[-1],pick)
    pick=np.where(np.isnan(x),0x7f,pick)
    sign=np.where((x<0)|((x==0)&np.signbit(x)),0x80,0)
    return (pick|sign).astype(np.uint32)
if runbin("gfx1201_cvtpk_fp8_a"):
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
    b0=O&0xff; b1=(O>>8)&0xff; b2=(O>>16)&0xff; b3=(O>>24)&0xff
    for mode in ["rn","rz"]:
        ea=fp8_cvt(F.astype(np.float64),4,3,mode); eb=fp8_cvt(Bf.astype(np.float64),4,3,mode)
        for nm,(x,y) in {"b0=A,b1=B":(ea,eb),"b0=B,b1=A":(eb,ea)}.items():
            bad=np.count_nonzero((b0!=x)|(b1!=y))
            out(f"PKFP8 map mode={mode} {nm} bad={int(bad)}/{N}")
    out(f"PKFP8 byte2 nonzero={int(np.count_nonzero(b2))} byte3 nonzero={int(np.count_nonzero(b3))}")
    i=5; out(f"PKFP8 sample i={i} F={F[i]} Bf={Bf[i]} gotbytes={b0[i]:02x},{b1[i]:02x} rnA={fp8_cvt(F[i:i+1].astype(np.float64),4,3,'rn')[0]:02x} rnB={fp8_cvt(Bf[i:i+1].astype(np.float64),4,3,'rn')[0]:02x} rzA={fp8_cvt(F[i:i+1].astype(np.float64),4,3,'rz')[0]:02x}")
out("JOB10C DONE")
