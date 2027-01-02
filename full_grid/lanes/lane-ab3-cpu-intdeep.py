#!/usr/bin/env python3
"""Lane AB3: CPU integer deep - int64/int32/int16/int8/uint8 matmul attempts at 1024/2048 timed, int32/int64 at 4096, and a CPU _int_mm attempt. Attempt everything: WONT text is the result. Full-grid run."""
import time, torch
cells=0
for dn,dt in [("int64",torch.int64),("int32",torch.int32),("int16",torch.int16),("int8",torch.int8),("uint8",torch.uint8)]:
    for n in (1024,2048):
        try:
            lo=0 if dn=="uint8" else -8
            a=torch.randint(lo,8,(n,n),dtype=dt); b=torch.randint(lo,8,(n,n),dtype=dt)
            c=a@b; t0=time.perf_counter()
            for _ in range(3): c=a@b
            secs=(time.perf_counter()-t0)/3
            print(f"RUNS cpu intdeep {dn} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s out={c.dtype}",flush=True); cells+=1
        except Exception as e: print(f"WONT cpu intdeep {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
for dn,dt in [("int64",torch.int64),("int32",torch.int32)]:
    try:
        n=4096
        a=torch.randint(-8,8,(n,n),dtype=dt); b=torch.randint(-8,8,(n,n),dtype=dt)
        t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
        print(f"RUNS cpu intdeep {dn} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s out={c.dtype} (1 rep)",flush=True); cells+=1
    except Exception as e: print(f"WONT cpu intdeep {dn} 4096^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
try:
    n=2048; a=torch.randint(-8,8,(n,n),dtype=torch.int8); b=torch.randint(-8,8,(n,n),dtype=torch.int8)
    c=torch._int_mm(a,b); t0=time.perf_counter()
    for _ in range(3): c=torch._int_mm(a,b)
    secs=(time.perf_counter()-t0)/3
    print(f"RUNS cpu int8-_int_mm {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s out={c.dtype}",flush=True); cells+=1
except Exception as e: print(f"WONT cpu int8-_int_mm 2048^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
