#!/usr/bin/env python3
"""Lane AT4: BF16 isolated per-device attempts on 5700 XT (dev1) and iGPU (dev2): linear 8192 and _scaled_mm bf16 attempt, each in a subprocess (segfault contained); plus emu linear grade. Full-grid run."""
import subprocess, sys, torch
cells=0
code="import torch,sys; d=int(sys.argv[1]); x=torch.randn(8192,8192,device=f'cuda:{d}',dtype=torch.bfloat16); w=torch.randn(8192,8192,device=f'cuda:{d}',dtype=torch.bfloat16); c=torch.nn.functional.linear(x,w); torch.cuda.synchronize(); print('RUNS isolated bf16 linear dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-linear dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-linear dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
code2="import torch,sys; d=int(sys.argv[1]); a=torch.randn(4096,4096,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(4096,4096,device=f'cuda:{d}',dtype=torch.bfloat16); sa=torch.ones((),device=f'cuda:{d}'); sb=torch.ones((),device=f'cuda:{d}'); c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16); torch.cuda.synchronize(); print('RUNS isolated bf16 scaled_mm dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code2,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-scaledmm dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-scaledmm dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
def emu(x): return x.bfloat16().float()
try:
    n=4096; g=torch.Generator().manual_seed(419)
    x=torch.randn(n,n,generator=g)*0.5; w=torch.randn(n,n,generator=g)*0.5; bias=torch.randn(n,generator=g)
    ref=x.double()@w.double().t()+bias.double(); c=emu(x)@emu(w).t()+emu(bias)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 linear grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del x,w,bias,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 linear grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
