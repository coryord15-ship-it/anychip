#!/usr/bin/env python3
"""Lane AU4: BF16 isolated per-device attempts on 5700 XT (dev1) and iGPU (dev2): einsum bmm 4096 and scaled_dot_product_attention 2048, each in a subprocess (segfault contained); plus emu SDPA grade. Full-grid run."""
import subprocess, sys, torch
cells=0
code="import torch,sys; d=int(sys.argv[1]); a=torch.randn(16,4096,4096,device=f'cuda:{d}',dtype=torch.bfloat16); b=torch.randn(16,4096,4096,device=f'cuda:{d}',dtype=torch.bfloat16); c=torch.einsum('bij,bjk->bik',a,b); torch.cuda.synchronize(); print('RUNS isolated bf16 einsum dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-einsum dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-einsum dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
code2="import torch,sys; d=int(sys.argv[1]); q=torch.randn(8,8,64,256,device=f'cuda:{d}',dtype=torch.bfloat16); k=torch.randn(8,8,256,64,device=f'cuda:{d}',dtype=torch.bfloat16); v=torch.randn(8,8,256,64,device=f'cuda:{d}',dtype=torch.bfloat16); o=torch.nn.functional.scaled_dot_product_attention(q,k,v); torch.cuda.synchronize(); print('RUNS isolated bf16 sdpa dev%d ok' % d)"
for d in (1,2):
    p=subprocess.run([sys.executable,"-c",code2,str(d)], capture_output=True, text=True, timeout=300)
    out=(p.stdout+p.stderr).strip().replace("\n"," ")[:200]
    if p.returncode==0: print(f"RUNS isolated-bf16-sdpa dev{d}: {out}", flush=True)
    else: print(f"WONT isolated-bf16-sdpa dev{d}: rc={p.returncode} {out}", flush=True)
    cells+=1
try:
    g=torch.Generator().manual_seed(437)
    q=torch.randn(2,4,128,32,generator=g)*0.5; k=torch.randn(2,4,128,32,generator=g)*0.5; v=torch.randn(2,4,128,32,generator=g)*0.5
    ref=torch.nn.functional.scaled_dot_product_attention(q.double(),k.double(),v.double())
    o=torch.nn.functional.scaled_dot_product_attention(q.bfloat16().float(),k.bfloat16().float(),v.bfloat16().float())
    err=((o.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 sdpa grade seq128 d32: mean-rel-err={err:.6f}", flush=True); cells+=1
    del q,k,v,ref,o
except Exception as e:
    print(f"EMU-WONT emu-bf16 sdpa grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
