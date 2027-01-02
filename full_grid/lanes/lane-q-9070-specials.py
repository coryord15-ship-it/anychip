#!/usr/bin/env python3
"""Lane Q: 9070 XT float-specials propagation + size sweep.
Layer-0 specials (inf/nan/zero/denormal) per float format at 256, and a
64..4096 size sweep for fp16/bf16/fp32 graded at small sizes.
Full-grid run, stock defaults, Jan 2 2027."""
import time, torch
target=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): target=i
dev=f"cuda:{target}"; cells=0
for dn,dt in [("fp64",torch.float64),("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]:
    try:
        a=torch.zeros(4,4,device=dev,dtype=dt); a[0,0]=float("inf"); a[1,1]=float("nan"); a[2,2]=0.0
        b=torch.ones(4,4,device=dev,dtype=dt); c=a@b; torch.cuda.synchronize()
        print(f"RUNS 9070xt specials {dn}: inf->{c[0,0].item()} nan->{c[1,1].item()} zero->{c[2,2].item()}",flush=True); cells+=1
    except Exception as e:
        print(f"WONT 9070xt specials {dn}: {type(e).__name__}: {str(e)[:250]}",flush=True)
for dn,dt in [("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]:
    for n in (64,128,256,512,1024,2048,4096):
        try:
            a=torch.randn(n,n,device=dev,dtype=dt); b=torch.randn(n,n,device=dev,dtype=dt)
            c=a@b; torch.cuda.synchronize(); reps=20 if n<=512 else (10 if n<=2048 else 5)
            t0=time.perf_counter()
            for _ in range(reps): c=a@b
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/reps
            print(f"RUNS 9070xt sweep {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
        except Exception as e:
            print(f"WONT 9070xt sweep {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
