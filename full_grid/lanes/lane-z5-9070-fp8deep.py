#!/usr/bin/env python3
"""Lane Z5: 9070 XT FP8 deep - e4m3/e5m2 scaled_mm at 2048/4096/8192 timed, error graded vs fp32 at 512 proxy, plus the rotation axis at e4m3 2048: plain quantize vs sign-rotation (random orthogonal sign/permutation mix) before quantize, graded vs fp64. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
for dn in ("float8_e4m3fn","float8_e5m2"):
    dt=getattr(torch,dn)
    for n in (2048,4096,8192):
        try:
            a=(torch.randn(n,n,device=dev)*0.1).to(dt); b=(torch.randn(n,n,device=dev)*0.1).to(dt)
            sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
            c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(10): c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/10
            print(f"RUNS 9070xt fp8deep {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
            del a,b,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt fp8deep {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
# error grade at 512 proxy
for dn in ("float8_e4m3fn","float8_e5m2"):
    dt=getattr(torch,dn); n=512
    try:
        a=torch.randn(n,n,device=dev)*0.1; b=torch.randn(n,n,device=dev)*0.1
        sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
        c=torch._scaled_mm(a.to(dt),b.to(dt).t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)
        ref=(a.double()@b.double().t())
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"RUNS 9070xt fp8deep {dn} errgrade {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
    except Exception as e: print(f"WONT 9070xt fp8deep {dn} errgrade {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
# rotation axis, e4m3 at 2048, CPU-graded emulation of the quantize step (native scaled_mm has no rotation input; rotation is a pre-transform)
n=2048
try:
    g=torch.Generator().manual_seed(7)
    a=torch.randn(n,n,generator=g)*0.1; b=torch.randn(n,n,generator=g)*0.1
    ref=a.double()@b.double()
    dt=torch.float8_e4m3fn
    for mode in ("norot","rot"):
        if mode=="rot":
            sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0)
            aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
        else:
            aa,bb=a,b
        qa=aa.to(dt).float(); qb=bb.to(dt).float()
        c=qa@qb
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS 9070xt fp8deep e4m3 rotation {mode} {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
except Exception as e: print(f"EMU-WONT 9070xt fp8deep e4m3 rotation {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
