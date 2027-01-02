#!/usr/bin/env python3
"""Lane AA1: 9070 XT block-scaled formats - native attempts first (dtype lookup + _scaled_mm with block-style scales), each WONT recorded with its real error, then GPU emulation deep: block-32 shared e8m0 scale (block-16 for NVFP4), element quantize, GEMM fp32 on the 9070, error graded vs fp64 at 1024, timed at 2048/4096, rotation axis for the 4-bit formats at 2048. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
FMTS=[("mxfp8-e4m3","float8_e4m3fn",32,448.0),("mxfp8-e5m2","float8_e5m2",32,57344.0),("mxfp6-e2m3",None,32,7.5),("mxfp4-e2m1",None,32,6.0),("mxint8",None,32,127.0),("nvfp4-e2m1",None,16,6.0)]
# native attempts
for name,dtname,blk,mx in FMTS:
    try:
        dt=getattr(torch,dtname) if dtname else getattr(torch,name.replace("-","_"))
        print(f"RUNS 9070xt blockscale native-dtype {name}: dtype {dt}",flush=True); cells+=1
    except Exception as e:
        print(f"WONT 9070xt blockscale native-dtype {name}: {type(e).__name__}: {str(e)[:200]}",flush=True)
    try:
        a=torch.randn(256,256,device=dev)*0.1; b=torch.randn(256,256,device=dev)*0.1
        sa=torch.ones(256,256//blk,device=dev); sb=torch.ones(256,256//blk,device=dev)
        c=torch._scaled_mm(a.to(torch.float8_e4m3fn),b.to(torch.float8_e4m3fn).t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)
        torch.cuda.synchronize(); print(f"RUNS 9070xt blockscale scaled_mm-blockscales {name} 256^3 (fp8 carrier)",flush=True); cells+=1
    except Exception as e:
        print(f"WONT 9070xt blockscale scaled_mm-blockscales {name} 256^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
def q_elem(x, name):
    if name=="mxfp8-e4m3": return x.to(torch.float8_e4m3fn).float()
    if name=="mxfp8-e5m2": return x.to(torch.float8_e5m2).float()
    if name=="mxint8": return torch.clamp(torch.round(x),-127,127)
    # e2m3 / e2m1 manual grids, unit scale (block scale applied outside)
    if "e2m3" in name: levels=torch.tensor([0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,5,6,7,0,-.25,-.5,-.75,-1,-1.25,-1.5,-1.75,-2,-2.5,-3,-3.5,-4,-5,-6,-7],device=x.device)
    else: levels=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device=x.device)
    idx=(x.unsqueeze(-1)-levels).abs().argmin(-1); return levels[idx]
def block_q(x, name, blk):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk)
    mxv=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8)
    cap=448.0 if "e4m3" in name else 57344.0 if "e5m2" in name else 127.0 if "int8" in name else 6.0
    import math
    scale=torch.exp2(torch.ceil(torch.log2(mxv/cap)))
    return (q_elem(xb/scale,name)*scale).reshape(shp)
for name,dtname,blk,mx in FMTS:
    for n in (2048,4096):
        try:
            a=torch.randn(n,n,device=dev)*0.3; b=torch.randn(n,n,device=dev)*0.3
            qa=block_q(a,name,blk); qb=block_q(b,name,blk)
            c=qa@qb; torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(5): c=qa@qb
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"EMU-RUNS 9070xt blockscale {name} blk{blk} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (fp32 carrier)",flush=True); cells+=1
            del a,b,qa,qb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"EMU-WONT 9070xt blockscale {name} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
    try:
        n=1024; g=torch.Generator().manual_seed(3)
        a=torch.randn(n,n,generator=g)*0.3; b=torch.randn(n,n,generator=g)*0.3
        ref=a.double()@b.double()
        qa=block_q(a.to(dev),name,blk).cpu(); qb=block_q(b.to(dev),name,blk).cpu()
        c=qa@qb; err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS 9070xt blockscale {name} errgrade {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT 9070xt blockscale {name} errgrade: {type(e).__name__}: {str(e)[:200]}",flush=True)
# rotation axis for 4-bit block formats at 2048 (CPU-graded, GPU quantize)
for name,dtname,blk,mx in FMTS:
    if "fp4" not in name: continue
    try:
        n=2048; g=torch.Generator().manual_seed(7)
        a=torch.randn(n,n,generator=g)*0.3; b=torch.randn(n,n,generator=g)*0.3; ref=a.double()@b.double()
        for mode in ("norot","rot"):
            aa,bb=a,b
            if mode=="rot":
                sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0); aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
            qa=block_q(aa.to(dev),name,blk).cpu(); qb=block_q(bb.to(dev),name,blk).cpu()
            c=qa@qb; err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS 9070xt blockscale {name} rotation {mode} {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT 9070xt blockscale {name} rotation: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
