#!/usr/bin/env python3
"""Lane AR4: BF16 (focus) isolated per-device attempts on 5700 XT (dev1) and iGPU (dev2): the CONFIRMED skinny shape 1024x16384x1024 and a long-K shape 2048x32768x2048, each in a subprocess (segfault contained, WONT rc recorded); plus emulation-track grades of both shapes. Full-grid run."""
import subprocess, sys, torch
cells=0
code="import torch,sys; d=int(sys.argv[1]); a=torch.randn(1024,16384,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(16384,1024,device=f'cuda:{d}',dtype=torch.bfloat16); c=a@b; torch.cuda.synchronize(); print('RUNS isolated bf16 skinny 1024x16384x1024 dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-skinny dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-skinny dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
code2="import torch,sys; d=int(sys.argv[1]); a=torch.randn(2048,32768,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(32768,2048,device=f'cuda:{d}',dtype=torch.bfloat16); c=a@b; torch.cuda.synchronize(); print('RUNS isolated bf16 longK 2048x32768x2048 dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code2,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-longk dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-longk dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
def emu(x): return x.bfloat16().float()
for (m,k,n,seed) in ((1024,16384,1024,349),(2048,32768,2048,351)):
    try:
        g=torch.Generator().manual_seed(seed)
        a=torch.randn(m,k,generator=g)*0.1; b=torch.randn(k,n,generator=g)*0.1
        ref=a.double()@b.double(); c=emu(a)@emu(b)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS emu-bf16 grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT emu-bf16 grade {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
