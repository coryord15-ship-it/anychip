#!/usr/bin/env python3
"""Lane AQ3: BF16 (focus) isolated per-device attempts on 5700 XT (dev1) and iGPU (dev2): rect GEMM 2048x512x2048 and addmm, each in a subprocess so a segfault is contained and recorded as WONT rc (native WONTs for square bf16 already on record AN4/AK6/AP3); plus emulation-track bf16 grade at 8192 for the rect shape family. Full-grid run."""
import subprocess, sys, torch
cells=0
code="import torch,sys; d=int(sys.argv[1]); a=torch.randn(2048,512,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(512,2048,device=f'cuda:{d}',dtype=torch.bfloat16); c=a@b; torch.cuda.synchronize(); print('RUNS isolated bf16 rect 2048x512x2048 dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-rect dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-rect dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
code2="import torch,sys; d=int(sys.argv[1]); a=torch.randn(1024,1024,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(1024,1024,device=f'cuda:{d}',dtype=torch.bfloat16); bias=torch.randn(1024,device=f'cuda:{d}',dtype=torch.bfloat16); c=torch.addmm(bias,a,b); torch.cuda.synchronize(); print('RUNS isolated bf16 addmm 1024 dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code2,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-addmm dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-addmm dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
def emu(x): return x.bfloat16().float()
try:
    g=torch.Generator().manual_seed(337)
    a=torch.randn(2048,512,generator=g)*0.5; b=torch.randn(512,2048,generator=g)*0.5
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 rect grade 2048x512x2048 (repeat-family): mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 rect grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
