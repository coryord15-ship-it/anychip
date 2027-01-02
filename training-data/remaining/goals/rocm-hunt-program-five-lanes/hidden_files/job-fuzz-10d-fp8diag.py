#!/usr/bin/env python3
"""Lane1 job10d: per-byte / per-magnitude diagnosis of v_cvt_pk_fp8_f32 asm
mismatches vs the table RN reference (the __hip_fp8 path graded 0 bad with
the same reference, so a real divergence pattern should be visible)."""
import glob, os, subprocess, sys
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"
def out(s=""): print(s,flush=True)
def run(cmd,timeout=300,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
ENV={"TENSILE_AUTO_GSU_ALGO":"1"}
rng2=np.random.default_rng(777)
N=1<<20
F=(rng2.standard_normal(N)*(2.0**rng2.integers(-30,20,size=N))).astype(np.float32)
Bf=(rng2.standard_normal(N)*100).astype(np.float32)
F.view(np.uint32).tofile(f"{D}/inA.bin"); Bf.view(np.uint32).tofile(f"{D}/inB.bin"); np.zeros(N,dtype=np.uint32).tofile(f"{D}/inC.bin")
rc,o=run(f"cd {D} && timeout 120 ./op_gfx1201_cvtpk_fp8_a 0 '9070' {D}",timeout=180,env=ENV)
out("run: "+o.strip().replace("\n"," | ")[:200])
O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
def fp8_table():
    bias=7; codes=np.arange(256)
    sign=((codes>>7)&1).astype(np.float64); e=((codes>>3)&31).astype(np.int64); m=(codes&7).astype(np.float64)
    val=np.where(e==0, m/8*(2.0**(1-bias)), (1+m/8)*(2.0**(e-bias)))
    val=np.where((e==15)&(m==7), np.nan, val)
    return np.where(sign>0,-val,val), codes
def fp8_rn(x):
    vals,codes=fp8_table(); pos=vals[0:128]; finite=np.isfinite(pos)
    fv=pos[finite]; fc=codes[0:128][finite]; ax=np.abs(x)
    idx=np.clip(np.searchsorted(fv,ax),1,len(fv)-1)
    lo=fc[idx-1]; hi=fc[idx]; dlo=ax-fv[idx-1]; dhi=fv[idx]-ax
    pick=np.where(dhi<dlo,hi,np.where(dlo<dhi,lo,np.where(hi%2==0,hi,lo)))
    pick=np.where(ax>fv[-1],fc[-1],pick)
    pick=np.where(np.isnan(x),0x7f,pick)
    sign=np.where((x<0)|((x==0)&np.signbit(x)),0x80,0)
    return (pick|sign).astype(np.uint32)
ea=fp8_rn(F.astype(np.float64)); eb=fp8_rn(Bf.astype(np.float64))
b0=O&0xff; b1=(O>>8)&0xff
bad0=b0!=ea; bad1=b1!=eb
out(f"bad byte0(A)={int(bad0.sum())} byte1(B)={int(bad1.sum())}")
for nm,bad,x in [("A",bad0,F),("B",bad1,Bf)]:
    ax=np.abs(x.astype(np.float64))
    for lo,hi in [(0,2**-10),(2**-10,2**-6),(2**-6,1),(1,16),(16,256),(256,1e9)]:
        m=(ax>=lo)&(ax<hi)
        out(f" {nm} |x| in [{lo},{hi}): n={int(m.sum())} bad={int((bad&m).sum())}")
idx=np.nonzero(bad0|bad1)[0]
for i in idx[:8]:
    out(f" FAIL i={i} A={F[i]} B={Bf[i]} got0={b0[i]:02x} want0={ea[i]:02x} got1={b1[i]:02x} want1={eb[i]:02x}")
out("JOB10D DONE")
