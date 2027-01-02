#!/usr/bin/env python3
"""Lane AT2: CPU BF16 massive whole cells that were thought owed: AS3 measured 3.7057 TFLOP/s chunked at 12288 (total 1.0s), so the AQ2-era projection of ~100 min for 24576 was a misestimate - at the measured rate the whole 24576 cell is seconds. This lane runs 24576 NN in 12 row-block chunks and 32768 NN in 16 row-block chunks (S16 chunking, per-chunk prints, threads recorded), closing the owed whole cells. PRE-CHECK first. Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
try:
    a=torch.randn(2048,2048,dtype=torch.bfloat16); b=torch.randn(2048,2048,dtype=torch.bfloat16)
    t0=time.perf_counter(); c=a@b; s=time.perf_counter()-t0
    print(f"RUNS cpu bf16 PRECHECK NN 2048^3: {2.0*2048**3/s/1e12:.4f} TFLOP/s ({s:.3f}s) threads={torch.get_num_threads()}", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"WONT cpu bf16 PRECHECK 2048: {type(e).__name__}: {str(e)[:200]}", flush=True)
for n in (24576,32768):
    try:
        rb=2048; a=torch.randn(n,n,dtype=torch.bfloat16); b=torch.randn(n,n,dtype=torch.bfloat16)
        tot=0.0
        for j in range(n//rb):
            t0=time.perf_counter(); c=a[j*rb:(j+1)*rb]@b; s=time.perf_counter()-t0; tot+=s
            print(f"RUNS cpu bf16 NN {n}^3 chunk{j}: {2.0*rb*n*n/s/1e12:.4f} TFLOP/s ({s:.2f}s)", flush=True)
            del c
        print(f"RUNS cpu bf16 NN {n}^3 chunked-total: {2.0*n**3/tot/1e12:.4f} TFLOP/s ({tot:.1f}s, {n//rb} chunks) threads={torch.get_num_threads()}", flush=True); cells+=1
        del a,b
    except Exception as e:
        print(f"WONT cpu bf16 NN {n} chunked: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
