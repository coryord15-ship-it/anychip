#!/usr/bin/env python3
"""Session 7 diag: separate fresh-stream cost from true overlap behaviour
(#567/#571 confound check). Also prints the batched _scaled_mm error."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, time
import torch
t0 = time.time()
def prog(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)
dev = 'cuda'; E4 = torch.float8_e4m3fn
torch.manual_seed(7)
R1 = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_torch1.json')))
prog(f"batched record: {json.dumps(R1.get('batched'))[:600]}")

def mk(M, N, K, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def walltime(fn, reps=5, warm=2):
    ts = []
    for i in range(warm + reps):
        torch.cuda.synchronize(); w = time.perf_counter(); fn(); torch.cuda.synchronize()
        if i >= warm: ts.append((time.perf_counter() - w) * 1000)
    ts.sort(); return ts[len(ts)//2]

a, b, sa, sb = mk(2048, 2048, 4096)
solo = walltime(lambda: smm(a, b, sa, sb))
prog(f'solo wall: {solo:.4f} ms')
# arm B: fresh streams per rep (the original #567 construction)
def fresh():
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s1): smm(a, b, sa, sb)
    with torch.cuda.stream(s2): smm(a, b, sa, sb)
prog(f'arm B fresh streams: {walltime(fresh):.4f} ms')
# arm A: pre-created streams reused
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
def pre():
    with torch.cuda.stream(s1): smm(a, b, sa, sb)
    with torch.cuda.stream(s2): smm(a, b, sa, sb)
prog(f'arm A pre-created streams: {walltime(pre):.4f} ms')
# arm C: serial on one pre-created stream
def serial():
    with torch.cuda.stream(s1): smm(a, b, sa, sb); smm(a, b, sa, sb)
prog(f'arm C serial one stream: {walltime(serial):.4f} ms')
# arm D: stream creation cost alone
def mkstreams():
    torch.cuda.Stream(); torch.cuda.Stream()
prog(f'arm D create 2 streams (no work): {walltime(mkstreams, reps=7):.4f} ms')
# arm E: first-use cost of a fresh stream (one GEMM), per-rep fresh
def firstuse():
    s = torch.cuda.Stream()
    with torch.cuda.stream(s): smm(a, b, sa, sb)
prog(f'arm E fresh stream single GEMM: {walltime(firstuse):.4f} ms')
def warmone():
    with torch.cuda.stream(s1): smm(a, b, sa, sb)
prog(f'arm E2 warm stream single GEMM: {walltime(warmone):.4f} ms')
# #571 redo with pre-created, pre-warmed streams; both orders
al, bl, sal, sbl = mk(512, 512, 32768, seed=5)
asm, bsm, sasm, sbsm = mk(512, 512, 512, seed=6)
def arm571(prio_short, tag):
    sL = torch.cuda.Stream(priority=1)
    sS = torch.cuda.Stream(priority=prio_short)
    # warm both streams
    with torch.cuda.stream(sL): smm(asm, bsm, sasm, sbsm)
    with torch.cuda.stream(sS): smm(asm, bsm, sasm, sbsm)
    torch.cuda.synchronize()
    vals = []
    for _ in range(3):
        with torch.cuda.stream(sL):
            for _ in range(6): smm(al, bl, sal, sbl)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(sS):
            e0.record()
            for _ in range(6): smm(asm, bsm, sasm, sbsm)
            e1.record()
        torch.cuda.synchronize()
        vals.append(e0.elapsed_time(e1))
    prog(f'571 redo {tag}: short kernel ms {vals}')
arm571(-1, 'short_on_high(warm)')
arm571(0, 'short_on_default(warm)')
prog('diag COMPLETE')
