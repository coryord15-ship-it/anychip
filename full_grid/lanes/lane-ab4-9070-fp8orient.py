#!/usr/bin/env python3
"""Lane AB4: 9070 XT FP8 deep 2 - scaled_mm orientations at 8192 (NN/NT/TN/TT attempts for e4m3 and e5m2), a 12288 massive attempt per format, and the e5m2 rotation axis at 2048 (norot/rot, CPU-graded emulation of the quantize step, mirroring lane Z5's e4m3 pair). WONT text is the result. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
def orient(a,b,mode):
    if mode=="NN": return a, b
    if mode=="NT": return a, b.t()
    if mode=="TN": return a.t(), b
    return a.t(), b.t()
for dn in ("float8_e4m3fn","float8_e5m2"):
    dt=getattr(torch,dn)
    for mode in ("NN","NT","TN","TT"):
        try:
            n=8192
            a0=torch.randn(n,n,device=dev)*0.1; b0=torch.randn(n,n,device=dev)*0.1
            a,b=orient(a0.to(dt),b0.to(dt),mode)
            sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
            c=torch._scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(5): c=torch._scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.float32)
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"RUNS 9070xt fp8orient {dn} {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
            del a0,b0,a,b,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt fp8orient {dn} {mode} 8192^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
    try:
        n=12288
        a=(torch.randn(n,n,device=dev)*0.1).to(dt); b=(torch.randn(n,n,device=dev)*0.1).to(dt)
        sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
        c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize()
        t0=time.perf_counter(); c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize(); secs=time.perf_counter()-t0
        print(f"RUNS 9070xt fp8massive {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (1 rep)",flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt fp8massive {dn} 12288^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
try:
    n=2048; g=torch.Generator().manual_seed(7)
    a=torch.randn(n,n,generator=g)*0.1; b=torch.randn(n,n,generator=g)*0.1
    ref=a.double()@b.double(); dt=torch.float8_e5m2
    for mode in ("norot","rot"):
        if mode=="rot":
            sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0)
            aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
        else: aa,bb=a,b
        c=aa.to(dt).float()@bb.to(dt).float()
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS 9070xt fp8deep e5m2 rotation {mode} {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
except Exception as e: print(f"EMU-WONT 9070xt fp8deep e5m2 rotation 2048^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
