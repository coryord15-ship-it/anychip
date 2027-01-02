#!/usr/bin/env python3
"""Lane AS4: BF16 isolated per-device attempts on 5700 XT (dev1) and iGPU (dev2): bmm 32x2048 and addmm 8192, each in a subprocess (segfault contained, WONT rc recorded); plus emulation-track grades of both. Full-grid run."""
import subprocess, sys, torch
cells=0
code="import torch,sys; d=int(sys.argv[1]); a=torch.randn(32,2048,2048,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(32,2048,2048,device=f'cuda:{d}',dtype=torch.bfloat16); c=torch.bmm(a,b); torch.cuda.synchronize(); print('RUNS isolated bf16 bmm dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-bmm dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-bmm dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
code2="import torch,sys; d=int(sys.argv[1]); a=torch.randn(8192,8192,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(8192,8192,device=f'cuda:{d}',dtype=torch.bfloat16); bias=torch.randn(8192,device=f'cuda:{d}',dtype=torch.bfloat16); c=torch.addmm(bias,a,b); torch.cuda.synchronize(); print('RUNS isolated bf16 addmm dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code2,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-addmm dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-addmm dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
def emu(x): return x.bfloat16().float()
try:
    g=torch.Generator().manual_seed(405)
    a=torch.randn(32,1024,1024,generator=g)*0.5; b=torch.randn(32,1024,1024,generator=g)*0.5
    ref=a[0].double()@b[0].double(); c=torch.bmm(emu(a),emu(b))
    err=((c[0].double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 bmm grade 32x1024 slice0: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 bmm grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=4096; g=torch.Generator().manual_seed(407)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5; bias=torch.randn(n,generator=g)
    ref=a.double()@b.double()+bias.double(); c=emu(a)@emu(b)+emu(bias)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 addmm grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,bias,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 addmm grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
