#!/usr/bin/env python3
"""Lane AR6: S18 CHECK-UP (mini) of AQ2's CPU bf16 bmm grade: AQ2 slice0 err 0.057700 vs emu bmm grades 0.030262 (AP4) / 0.020134 (AQ4) - ~2x deviation, FLAGGED S18(a). Recheck: native CPU bf16 bmm grade on 5 slices x 2 seeds at 1024 + emu-track grade of the identical inputs, interleaved, so a slice/seed artifact separates from a real native-path effect. Thread line logged. Full-grid run."""
import torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
def emu(x): return x.bfloat16().float()
for seed in (331,357):
    try:
        g=torch.Generator().manual_seed(seed)
        a=torch.randn(32,1024,1024,generator=g)*0.5; b=torch.randn(32,1024,1024,generator=g)*0.5
        cb=torch.bmm(a.bfloat16(),b.bfloat16()); ce=emu(a)@emu(b)
        for sl in (0,7,15,23,31):
            ref=a[sl].double()@b[sl].double()
            en=((cb[sl].double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            ee=((ce[sl].double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"RUNS cpu bf16 bmm grade seed{seed} slice{sl}: native-err={en:.6f} emu-err={ee:.6f}", flush=True)
        cells+=1
        del a,b,cb,ce
    except Exception as e:
        print(f"WONT cpu bf16 bmm recheck seed{seed}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
