#!/usr/bin/env python3
"""Lane AB6: sub-4-bit deep on the 9070 XT - native dtype attempts first (int4/uint4/fp4 names, WONT text recorded), then GPU emulation deep: int3/int2/ternary/binary/e2m1 quantize on GPU, GEMM fp32 carrier timed at 2048/4096, and the rotation axis (norot/rot) graded at 2048 for int2 and e2m1. Extends lane Z6 (CPU emulation) to depth on the 9070. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
for name in ("int4","uint4","float4_e2m1fn_x2","quint4x2","qint4x2"):
    try:
        dt=getattr(torch,name); print(f"RUNS 9070xt sub4 native-dtype {name}: dtype {dt}",flush=True); cells+=1
    except Exception as e: print(f"WONT 9070xt sub4 native-dtype {name}: {type(e).__name__}: {str(e)[:200]}",flush=True)
def q_int(x,bits):
    hi=2**(bits-1)-1; shp=x.shape; xb=x.reshape(shp[0],shp[1]//256,256)
    m=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8); s=m/hi
    return (torch.clamp(torch.round(xb/s),-hi-1,hi)*s).reshape(shp)
def q_tern(x):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//256,256)
    m=xb.abs().mean(dim=2,keepdim=True).clamp(min=1e-8)
    return (torch.clamp(torch.round(xb/m),-1,1)*m).reshape(shp)
def q_bin(x):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//256,256)
    m=xb.abs().mean(dim=2,keepdim=True).clamp(min=1e-8)
    return (torch.where(xb>=0,1.0,-1.0)*m).reshape(shp)
E2M1=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
def q_e2m1(x):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//256,256)
    mxv=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8)
    import math
    scale=torch.exp2(torch.ceil(torch.log2(mxv/6.0)))
    lv=E2M1.to(x.device); u=(xb/scale)
    idx=(u.unsqueeze(-1)-lv).abs().argmin(-1)
    return (lv[idx]*scale).reshape(shp)
FMTS=[("int3",lambda x:q_int(x,3)),("int2",lambda x:q_int(x,2)),("ternary",q_tern),("binary",q_bin),("e2m1",q_e2m1)]
for name,q in FMTS:
    for n in (2048,4096):
        try:
            a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
            qa=q(a); qb=q(b); c=qa@qb; torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(5): c=qa@qb
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"EMU-RUNS 9070xt sub4 {name} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (fp32 carrier)",flush=True); cells+=1
            del a,b,qa,qb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"EMU-WONT 9070xt sub4 {name} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
for name,q in [("int2",lambda x:q_int(x,2)),("e2m1",q_e2m1)]:
    try:
        n=2048; g=torch.Generator().manual_seed(7)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5; ref=a.double()@b.double()
        for mode in ("norot","rot"):
            aa,bb=a,b
            if mode=="rot":
                sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0); aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
            qa=q(aa.to(dev)).cpu(); qb=q(bb.to(dev)).cpu()
            c=qa@qb; err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS 9070xt sub4 {name} rotation {mode} {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT 9070xt sub4 {name} rotation: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
