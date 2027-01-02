#!/usr/bin/env python3
"""Phase 2 pipeline, stage A (the milestone): subject Q4_K_M GGUF ->
F16 master (llama-quantize) -> baseline Q8_0 through the identical
path -> load check of the baseline artifact in the C1 config.
Disk discipline (NVMe free = 236 GB at recon): candidates are built
one at a time later; this stage peaks at ~107 GB.
Desktop headroom rule: niced; llama-quantize threads capped at 8.
"""
import json, os, subprocess, time

os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS", "8")

LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
SUBJECT = ("~/.lmstudio/models/unsloth/"
           "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
P2 = "/mnt/nvme-stage/auth-work/phase2"
F16 = f"{P2}/qwen4-f16.gguf"
BASE_Q8 = f"{P2}/qwen4-q8_0-baseline.gguf"
ACT = "~/joe-link/activity.json"
os.environ["LD_LIBRARY_PATH"] = LLAMA + ":" + os.environ.get("LD_LIBRARY_PATH", "")
os.makedirs(P2, exist_ok=True)

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def activity(progress, state="running"):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9070 XT (gfx1201)",
                       "working_on": "spillover pipeline",
                       "started": time.strftime("%I:%M %p"),
                       "state": state, "progress": progress}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def free_gb():
    st = os.statvfs("/mnt/nvme-stage")
    return st.f_bavail * st.f_frsize / 1e9

def run(cmd, timeout=6900, env_extra=None):
    hb(f"$ {cmd[:150]}")
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    tail = []
    last = 0
    while True:
        line = p.stdout.readline()
        if line:
            tail.append(line)
            tail = tail[-25:]
            if time.time() - last > 120:
                last = time.time()
                hb(f"  ... {int(time.time()-t0)}s elapsed, "
                   f"nvme free {free_gb():.0f} GB")
        elif p.poll() is not None:
            break
        if time.time() - t0 > timeout:
            p.kill()
            return -9, "".join(tail)
    return p.wait(), "".join(tail)

def quantize(src, dst, outtype):
    if os.path.exists(dst) and os.path.getsize(dst) > 1e9:
        hb(f"quantize skip (exists): {os.path.basename(dst)}")
        return 0
    rc, out = run(f"{LLAMA}/llama-quantize --allow-requantize {src} {dst} {outtype} 8")
    if rc == 0:
        hb(f"quantize OK -> {os.path.basename(dst)} "
           f"({os.path.getsize(dst)/1e9:.2f} GB)")
    else:
        hb(f"quantize FAILED rc={rc}: {out[-800:]}")
    return rc

activity("stage 1: dequantize subject to F16")
hb(f"nvme free at start: {free_gb():.1f} GB")
if quantize(SUBJECT, F16, "F16") != 0:
    hb("ABORT: F16 dequantize failed")
    raise SystemExit(2)
hb(f"F16 master: {os.path.getsize(F16)/1e9:.2f} GB")

activity("stage 2: baseline Q8_0")
if quantize(F16, BASE_Q8, "Q8_0") != 0:
    hb("ABORT: baseline Q8_0 failed")
    raise SystemExit(2)

activity("stage 2: baseline load check (C1)")
# December's champion n-cpu-moe 20 was fitted to the 35 GB Q4_K_M
# original; the Q8_0 artifacts are 60 GB and OOM the 16 GB card at 20
# (verbatim: "cudaMalloc failed: out of memory", 19.65 GB alloc).
# Ladder up until the C1 shape (9070 alone + expert offload) fits;
# the winning value becomes C1's recorded fit for every C1 run.
C1_MOE = None
for moe_try in (30, 34, 38, 40):
    rc, out = run(f"{LLAMA}/llama-cli -m {BASE_Q8} -ngl 99 "
                  f"--n-cpu-moe {moe_try} "
                  "-p 'The city of Paris is the capital of France. The "
                  "city of Berlin is the capital of' -n 16 --temp 0 "
                  "--no-warmup",
                  timeout=1800, env_extra={"HIP_VISIBLE_DEVICES": "0"})
    hb(f"load check n-cpu-moe {moe_try}: rc={rc}")
    if rc == 0:
        C1_MOE = moe_try
        print(out[-1200:], flush=True)
        break
    print(out[-500:], flush=True)
if C1_MOE is None:
    hb("ABORT: baseline Q8_0 load check failed at every rung")
    raise SystemExit(2)
hb(f"C1 FIT: --n-cpu-moe {C1_MOE} (Q8_0 artifacts; December's 20 was "
   f"fitted to the Q4_K_M original)")
open(f"{P2}/c1_moe.txt", "w").write(str(C1_MOE) + "\n")
activity("pipeline stage A complete", state="done")
hb("MILESTONE: F16 master + baseline Q8_0 built and load-checked")
print(json.dumps({
    "f16_gb": round(os.path.getsize(F16) / 1e9, 2),
    "baseline_q8_gb": round(os.path.getsize(BASE_Q8) / 1e9, 2),
    "nvme_free_gb": round(free_gb(), 1),
    "c1_n_cpu_moe": C1_MOE,
}, indent=1), flush=True)
