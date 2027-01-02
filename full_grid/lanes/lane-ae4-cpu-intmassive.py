#!/usr/bin/env python3
"""Lane AE4: CPU integer massive depth: int32/int64 at 8192, int16/int8 at
4096, uint8 at 4096 — 1 rep timed, exactness checked vs int64 reference at
1024 for int16/int8 paths. Extends AB3 to the massive rungs. Full-grid run."""
import time, torch
cells=0
for dn,dt,n in (("int32",torch.int32,8192),("int64",torch.int64,8192),("int16",torch.int16,4096),("int8",torch.int8,4096),("uint8",torch.uint8,4096)):
    try:
        g=torch.Generator().manual_seed(17)
        lim=4 if dt!=torch.uint8 else 8
        a=torch.randint(0 if dt==torch.uint8 else -lim,lim,(n,n),generator=g).to(dt)
        b=torch.randint(0 if dt==torch.uint8 else -lim,lim,(n,n),generator=g).to(dt)
        t0=time.perf_counter()
        if dt in (torch.int8,torch.int16,torch.uint8):
            c=a.int()@b.int()
        else:
            c=a@b
        secs=time.perf_counter()-t0
        print(f"RUNS cpu intmassive {dn} {n}^3 via {c.dtype}: {2.0*n**3/secs/1e12:.4f} TFLOP/s (1 rep, {secs:.1f}s)",flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"WONT cpu intmassive {dn} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
for dn,dt in (("int16",torch.int16),("int8",torch.int8)):
    try:
        n=1024; g=torch.Generator().manual_seed(19)
        a=torch.randint(-4,4,(n,n),generator=g).to(dt); b=torch.randint(-4,4,(n,n),generator=g).to(dt)
        c=(a.int()@b.int()); ref=(a.long()@b.long())
        print(f"RUNS cpu intgrade {dn} {n}^3: exact={bool((c.long()==ref).all())}",flush=True); cells+=1
    except Exception as e:
        print(f"WONT cpu intgrade {dn}: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
