#!/usr/bin/env python3
"""Lane1 job09: edge corpus on all three cards, reusing compiled op binaries
from jobs 02-08. Exhaustive f16 patterns (65536) for cvt_f32_f16, exhaustive
fp8 codes (256) for cvt_f32_fp8, edge float lists for cvt_f16 rn/rz + fp8,
edge pk_f16 pairs with NaN-split grading, dot edge patterns where a binary
exists. CPU reference in numpy."""
import glob, json, os, subprocess, sys, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"
PH="~/joe-link/hunt-fuzz-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(i,state,note):
    try:
        d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
    except Exception as e: out("FLIP FAIL "+str(e))
def run(cmd,timeout=300,env=None):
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
flip(8,"running","Job hunt-fuzz-09: edge corpus (exhaustive f16/fp8, denormals, NaN/Inf, extremes) on all 3 cards.")
CARDS=[("gfx1010",1,"5700",None),("gfx1201",0,"9070",{"TENSILE_AUTO_GSU_ALGO":"1"}),
       ("gfx1036",0,"Radeon",{"HIP_VISIBLE_DEVICES":"2","HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
def run_op(arch,dev,want,env,tag,A,B,C):
    binp=f"{D}/op_{arch}_{tag}"
    if not os.path.exists(binp): out(f"EDGE {arch} {tag}: NO BINARY (skipped)"); return None
    A.astype(np.uint32).tofile(f"{D}/inA.bin"); B.astype(np.uint32).tofile(f"{D}/inB.bin"); C.astype(np.uint32).tofile(f"{D}/inC.bin")
    rc,o=run(f"cd {D} && timeout 120 ./op_{arch}_{tag} {dev} '{want}' {D}",timeout=180,env=env)
    if rc!=0 or "RAN" not in o: out(f"EDGE {arch} {tag}: RUN FAIL rc={rc} {o[-200:]}"); return None
    return np.fromfile(f"{D}/out.bin",dtype=np.uint32)
def isnan16(b): return ((b&0x7c00)==0x7c00)&((b&0x03ff)!=0)
results={}
# --- exhaustive f16 -> f32
A=np.arange(65536,dtype=np.uint32); B=np.zeros(65536,dtype=np.uint32); C=np.zeros(65536,dtype=np.uint32)
exp=(A&0xffff).astype(np.uint16).view(np.float16).astype(np.float32).view(np.uint32)
nanin=isnan16((A&0xffff).astype(np.uint16))
for arch,dev,want,env in CARDS:
    O=run_op(arch,dev,want,env,"cvt_f32_f16",A,B,C)
    if O is None: continue
    bad=O!=exp
    out(f"EDGE {arch} cvt_f32_f16 exhaustive65536 bad={int(bad.sum())} bad_nonan={int((bad&~nanin).sum())} bad_nan={int((bad&nanin).sum())}")
    results[f"{arch}/cvt_f32_f16"]={"bad":int(bad.sum()),"bad_nonan":int((bad&~nanin).sum())}
# --- exhaustive fp8 code -> f32 (e4m3 table)
def fp8_table(ebits,mbits):
    bias=(1<<(ebits-1))-1; codes=np.arange(256)
    sign=((codes>>7)&1).astype(np.float64); e=((codes>>mbits)&((1<<ebits)-1)).astype(np.int64); m=(codes&((1<<mbits)-1)).astype(np.float64)
    val=np.where(e==0, m/(1<<mbits)*(2.0**(1-bias)), (1+m/(1<<mbits))*(2.0**(e-bias)))
    if ebits==5: val=np.where(e==31, np.where(m==0, np.inf, np.nan), val)
    else: val=np.where((e==15)&(m==(1<<mbits)-1), np.nan, val)
    return np.where(sign>0,-val,val)
tab=fp8_table(4,3); exp8=tab.astype(np.float32).view(np.uint32); nan8=np.isnan(tab)
A8=np.arange(256,dtype=np.uint32); Z8=np.zeros(256,dtype=np.uint32)
for arch,dev,want,env in CARDS:
    O=run_op(arch,dev,want,env,"cvt_f32_fp8e4m3",A8,Z8,Z8)
    if O is None: continue
    bad=O!=exp8
    out(f"EDGE {arch} cvt_f32_fp8e4m3 exhaustive256 bad={int(bad.sum())} bad_nonan={int((bad&~nan8).sum())} bad_nan={int((bad&nan8).sum())} (nan codes: got sample {O[127]:08x} want {exp8[127]:08x})")
    results[f"{arch}/cvt_f32_fp8"]={"bad":int(bad.sum()),"bad_nonan":int((bad&~nan8).sum())}
# --- f32 edge list -> f16 rn/rz, bf16 rn, fp8 e4m3/e5m2
edge_f=[0.0,-0.0,1.0,-1.0,65504.0,65519.0,65520.0,65536.0,1e10,-1e10,float('inf'),float('-inf'),float('nan'),
        2**-24,2**-25,2**-14,2**-15,1.5*2**-24,3*2**-25,2**-30,1e-45,0.1,1/3,448.0,449.0,464.0,2**-9,2**-10,
        2**-6,2**-7,240.0,256.0,57344.0,0.0999755859375,2048.0,2.0**127,-2.0**127,3.4e38,1e-38,5e-324]
EF=np.array(edge_f,dtype=np.float32); A=EF.view(np.uint32); B=np.zeros(len(EF),dtype=np.uint32); C=np.zeros(len(EF),dtype=np.uint32)
exp_rn=EF.astype(np.float16).view(np.uint16).astype(np.uint32)
def f16_rz(x):
    y=x.astype(np.float16).astype(np.float64); over=np.abs(y)>np.abs(x.astype(np.float64))
    bits=x.astype(np.float16).view(np.uint16).astype(np.int32); bits=np.where(over,bits-1,bits)
    return bits.astype(np.uint16).view(np.float16)
exp_rz=f16_rz(EF).view(np.uint16).astype(np.uint32)
nanf=np.isnan(EF.astype(np.float64))
for arch,dev,want,env in CARDS:
    for tag,exp in [("cvt_f16_rn",exp_rn),("cvt_f16_rz",exp_rz)]:
        O=run_op(arch,dev,want,env,tag,A,B,C)
        if O is None: continue
        bad=O!=exp
        out(f"EDGE {arch} {tag} edge{len(EF)} bad={int(bad.sum())} bad_nonan={int((bad&~nanf).sum())}")
        for i in np.nonzero(bad)[0]: out(f"  bad i={i} f={EF[i]} got={O[i]:04x} want={exp[i]:04x}")
        results[f"{arch}/{tag}"]=int(bad.sum())
# --- pk f16 edge pairs with nan split
pats=np.array([0x0000,0x8000,0x3c00,0xbc00,0x7bff,0xfbff,0x7c00,0xfc00,0x7e00,0xfe00,0x7d55,0x0001,0x8001,0x03ff,0x0400,0x3555,0x4c00,0x0000,0x3e00,0x1234],dtype=np.uint32)
pairs=[]
for x in pats:
    for y in pats: pairs.append((x,y))
A=np.array([p[0]|(p[1]<<16) for p in pairs],dtype=np.uint32); B=A.copy(); C=np.zeros(len(A),dtype=np.uint32)
# use A as both operands container: pk ops take a from A, b from B - set B = A shifted pattern: simpler: A holds (x,y) in halves for operand1, B holds (y,x)
B=np.array([p[1]|(p[0]<<16) for p in pairs],dtype=np.uint32)
def pk_exp(kind):
    alo=(A&0xffff).astype(np.uint16).view(np.float16); ahi=((A>>16)&0xffff).astype(np.uint16).view(np.float16)
    blo=(B&0xffff).astype(np.uint16).view(np.float16); bhi=((B>>16)&0xffff).astype(np.uint16).view(np.float16)
    with np.errstate(all="ignore"):
        rlo=(alo+blo) if kind=="add" else (alo*blo); rhi=(ahi+bhi) if kind=="add" else (ahi*bhi)
    return rlo.view(np.uint16).astype(np.uint32)|(rhi.view(np.uint16).astype(np.uint32)<<16)
def pk_nanmask():
    m=np.zeros(len(A),dtype=bool)
    for arr in [A,B]:
        lo=(arr&0xffff).astype(np.uint16); hi=((arr>>16)&0xffff).astype(np.uint16)
        m|=isnan16(lo)|isnan16(hi)
    return m
for arch,dev,want,env in CARDS:
    for tag,kind in [("pk_add_f16","add"),("pk_mul_f16","mul")]:
        O=run_op(arch,dev,want,env,tag,A,B,C)
        if O is None: continue
        exp=pk_exp(kind); bad=O!=exp; nm=pk_nanmask()
        # also count cases where expected is nan (result nan payload may differ)
        expnan=isnan16(exp.astype(np.uint16))|isnan16((exp>>16).astype(np.uint16))
        out(f"EDGE {arch} {tag} pairs{len(A)} bad={int(bad.sum())} bad_no-nan-involved={int((bad&~nm&~expnan).sum())} bad_nan_involved={int((bad&(nm|expnan)).sum())}")
        results[f"{arch}/{tag}"]={"bad":int(bad.sum()),"bad_nonan":int((bad&~nm&~expnan).sum())}
# --- dot edge patterns (1201/1036 binaries)
pats32=[0x00000000,0xffffffff,0x80808080,0x7f7f7f7f,0x01010101,0x80000001,0x01020304,0x05060708,0xff00ff00,0x00ff00ff,0x80800101,0x7fff80fe]
A=[];B=[];C=[]
for x in pats32:
    for y in pats32:
        A.append(x);B.append(y);C.append(0)
        A.append(x);B.append(y);C.append(0x7fffffff)
        A.append(x);B.append(y);C.append(0x80000000)
A=np.array(A,dtype=np.uint32);B=np.array(B,dtype=np.uint32);C=np.array(C,dtype=np.uint32)
def dot_exp(sz,sa,sb):
    n=32//sz; acc=C.astype(np.int64)-np.where(C>=0x80000000,1<<32,0); s=np.zeros(len(A),dtype=np.int64)
    for i in range(n):
        def ext(v):
            x=((v.astype(np.uint64)>>np.uint64(sz*i))&np.uint64((1<<sz)-1)).astype(np.int64)
            return x-np.where(((x>>(sz-1))&1)==1,1<<sz,0) if sa else x
        def extb(v):
            x=((v.astype(np.uint64)>>np.uint64(sz*i))&np.uint64((1<<sz)-1)).astype(np.int64)
            return x-np.where(((x>>(sz-1))&1)==1,1<<sz,0) if sb else x
        s=s+ext(A)*extb(B)
    return (acc+s).astype(np.uint32)
for arch,dev,want,env in CARDS:
    O=run_op(arch,dev,want,env,"dot4_i8",A,B,C)
    if O is None: continue
    for nm,(sa,sb) in {"ss":(True,True),"uu":(False,False)}.items():
        bad=int(np.count_nonzero(O!=dot_exp(8,sa,sb)))
        out(f"EDGE {arch} dot4_i8 cand={nm} bad={bad}/{len(A)}")
        results[f"{arch}/dot4_{nm}"]=bad
out("RESULTS "+json.dumps(results)[:1200])
flip(8,"done","Edge corpus done: "+json.dumps(results)[:800])
out("JOB DONE")
