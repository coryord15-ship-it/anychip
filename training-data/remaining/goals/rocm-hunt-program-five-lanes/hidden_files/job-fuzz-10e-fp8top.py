#!/usr/bin/env python3
"""Lane1 job10e: what is FP8 code 0x7f on gfx1201 hardware?
- v_cvt_f32_fp8 (single) on codes 0x7e,0x7f,0xfe,0xff -> 448/480/NaN?
- v_cvt_pk_fp8_f32 on NaN, +inf, 464, 465, 10000 inputs -> which code?
- same for BF8 (e5m2) top codes via v_cvt_f32_bf8 if it assembles."""
import glob, os, re, subprocess, sys
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
for _p in glob.glob("~/torch1201-venv/lib/python*/site-packages"):
    sys.path.insert(0,_p)
import numpy as np
D="~/hunt-fuzz"
def out(s=""): print(s,flush=True)
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
ENV={"TENSILE_AUTO_GSU_ALGO":"1"}
tmpl=open(f"{D}/op_gfx1201_cvtpk_fp8_a.cpp").read()
def make_op(tag, body):
    s=re.sub(r"__device__ uint32_t opfn\(uint32_t a, uint32_t b, uint32_t c\)\{.*?\n\}", "__device__ uint32_t opfn(uint32_t a, uint32_t b, uint32_t c){\n"+body+"\n}", tmpl, flags=re.S)
    open(f"{D}/op_{tag}.cpp","w").write(s)
    binp=f"{D}/op_{tag}"
    if os.path.exists(binp): os.remove(binp)
    rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1201 -o op_{tag} op_{tag}.cpp 2>&1 | grep -E 'error' | head -3",timeout=600)
    return os.path.exists(binp), o.strip()[:200]
def runbin(tag):
    rc,o=run(f"cd {D} && timeout 120 ./op_{tag} 0 '9070' {D}",timeout=180,env=ENV)
    return "RAN" in o
# cvt_f32_fp8: input code in low byte of a
ok,log=make_op("gfx1201_cvt_f32_fp8", 'float r; asm volatile("v_cvt_f32_fp8 %0, %1" : "=v"(r) : "v"(a)); return __float_as_uint(r);')
out(f"cvt_f32_fp8 built={ok} {log}")
codes=np.array([0x7d,0x7e,0x7f,0xfd,0xfe,0xff,0x3c,0xbc],dtype=np.uint32)
codes.tofile(f"{D}/inA.bin"); np.zeros(8,dtype=np.uint32).tofile(f"{D}/inB.bin"); np.zeros(8,dtype=np.uint32).tofile(f"{D}/inC.bin")
if ok and runbin("gfx1201_cvt_f32_fp8"):
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
    for i,c in enumerate(codes): out(f"FP8 code {c:02x} -> f32 bits {O[i]:08x} = {O[i:i+1].view(np.float32)[0]}")
# pk_fp8 on special floats
ok,log=make_op("gfx1201_cvtpk_fp8_a2", 'unsigned r=0; asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(r) : "v"(__uint_as_float(a)), "v"(__uint_as_float(b))); return r;')
vals=np.array([448.0,464.0,464.1,480.0,10000.0,float('inf'),float('nan'),-10000.0],dtype=np.float32)
vals.view(np.uint32).tofile(f"{D}/inA.bin"); np.zeros(8,dtype=np.float32).view(np.uint32).tofile(f"{D}/inB.bin"); np.zeros(8,dtype=np.uint32).tofile(f"{D}/inC.bin")
if ok and runbin("gfx1201_cvtpk_fp8_a2"):
    O=np.fromfile(f"{D}/out.bin",dtype=np.uint32)
    for i,v in enumerate(vals): out(f"PKFP8 in {v} -> byte0 {O[i]&0xff:02x}")
out("JOB10E DONE")
