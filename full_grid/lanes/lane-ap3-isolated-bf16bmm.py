#!/usr/bin/env python3
"""Lane AP3: BF16 (focus) isolated per-device batched-bmm attempts on 5700 XT (dev1) and iGPU (dev2), each in a subprocess so a segfault is contained and recorded as WONT rc; plus emulation-track bf16 rect grades (2048x512, 512x2048) on CPU. Native WONTs for plain bf16 GEMM already on record (AN4/AK6). Full-grid run."""
import subprocess, sys, torch
cells=0
code = "import torch,sys; d=int(sys.argv[1]); a=torch.randn(32,1024,1024,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(32,1024,1024,device=f'cuda:{d}',dtype=torch.bfloat16); c=torch.bmm(a,b); torch.cuda.synchronize(); print('RUNS isolated bf16 bmm 32x1024^3 dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-bmm dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-bmm dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
def emu(x): return x.bfloat16().float()
for (m,k,n) in ((2048,512,2048),(512,2048,512)):
    try:
        g=torch.Generator().manual_seed(311)
        a=torch.randn(m,k,generator=g)*0.5; b=torch.randn(k,n,generator=g)*0.5
        ref=a.double()@b.double(); c=emu(a)@emu(b)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS emu-bf16 rect grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT emu-bf16 rect grade {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
