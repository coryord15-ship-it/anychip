#!/usr/bin/env python3
"""Survey C+D part 2: the marshaling-yard prototype (torch level — llama.cpp
exposes no external staging-buffer API; that fact is recorded in the C+D
record from the CD1 flag survey). Question: for spilled-MoE-style fetches
(random expert slabs, host RAM -> 9070), does a pinned staging buffer feeding
right-sized bursts beat naive pageable copies?
Patterns: (A) direct pageable->GPU copies; (B) CPU stage into pinned buffer
(chunked at burst size) + async H2D, double-buffered. Plus pure H2D bandwidth:
pinned vs pageable at 16MB/128MB/1GB."""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
VENV = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
SNIP = textwrap.dedent("""
    import torch, time, random
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0))
    MB = 1024 * 1024
    def bw(fn, nbytes, reps=5):
        fn()  # warm
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps): fn()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        return nbytes / dt / 1e9
    # pure H2D: pinned vs pageable
    for size_mb in [16, 128, 1024]:
        n = size_mb * MB
        src_p = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        src_g = torch.empty(n, dtype=torch.uint8)
        dst = torch.empty(n, dtype=torch.uint8, device="cuda")
        gp = bw(lambda: dst.copy_(src_p, non_blocking=True), n)
        gg = bw(lambda: dst.copy_(src_g), n)
        print(f"H2D {size_mb}MB: pinned {gp:.1f} GB/s | pageable {gg:.1f} GB/s")
        del src_p, src_g, dst
        torch.cuda.empty_cache()
    # expert-fetch simulation: pool of 40 experts x 16MB in pageable RAM;
    # per round fetch 8 random experts (128MB) to the GPU
    random.seed(7)
    EXPERT = 16 * MB
    pool = torch.empty(40 * EXPERT, dtype=torch.uint8)  # pageable
    gpu_buf = torch.empty(8 * EXPERT, dtype=torch.uint8, device="cuda")
    rounds = 12
    def fetch_naive():
        for r in range(rounds):
            idx = random.sample(range(40), 8)
            for j, e in enumerate(idx):
                gpu_buf[j*EXPERT:(j+1)*EXPERT].copy_(pool[e*EXPERT:(e+1)*EXPERT])
        torch.cuda.synchronize()
    t0 = time.perf_counter(); fetch_naive(); dt = time.perf_counter() - t0
    total = rounds * 8 * EXPERT
    print(f"FETCH naive pageable: {dt:.2f}s for {total/1e9:.2f} GB = {total/dt/1e9:.1f} GB/s")
    for burst_mb in [4, 16, 64]:
        BURST = burst_mb * MB
        nbuf = max(1, EXPERT // BURST)
        stages = [torch.empty(BURST, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        def fetch_yard():
            random.seed(7)
            evs = [torch.cuda.Event(), torch.cuda.Event()]
            for r in range(rounds):
                idx = random.sample(range(40), 8)
                for j, e in enumerate(idx):
                    for c in range(nbuf):
                        st = stages[(c + j) % 2]
                        st.copy_(pool[e*EXPERT + c*BURST: e*EXPERT + (c+1)*BURST])
                        gpu_buf[j*EXPERT + c*BURST: j*EXPERT + (c+1)*BURST].copy_(st, non_blocking=True)
            torch.cuda.synchronize()
        t0 = time.perf_counter(); fetch_yard(); dt = time.perf_counter() - t0
        print(f"FETCH yard burst={burst_mb}MB: {dt:.2f}s = {total/dt/1e9:.1f} GB/s")
    print("CD2 INNER DONE")
""")
open("/tmp/cd2_torch.py", "w").write(SNIP)
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
rc, o = run(f"{VENV} /tmp/cd2_torch.py 2>&1 | grep -vE 'Warning|warn' | tail -14", timeout=1200, env=env)
out(o[-1600:])
out("CD2 DONE")
