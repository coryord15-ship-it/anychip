#!/usr/bin/env python3
"""CPU session diagnostic (job09b): why did job09 stop after fp32, and
why is OpenBLAS slow? Tests, in subprocesses so a fault cannot kill
the diagnostic itself:
 1. CPU affinity / cgroup limits visible to agent jobs.
 2. sgemm speed with default threads vs OPENBLAS_NUM_THREADS=12.
 3. numpy float16 matmul at 512^3 then 2048^3 (fault isolation)."""
import json, os, subprocess, sys, time

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

ACT = "~/joe-link/activity.json"
def activity(state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9900X3D (cpu)", "working_on": "CPU diagnostic - BLAS threads + fp16 matmul fault isolation",
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": "step 1 of 1 - diagnostic"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

activity("running")
try:
    hb(f"affinity cores visible: {len(os.sched_getaffinity(0))}, cpu_count={os.cpu_count()}")
    for p in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            hb(f"{p}: {open(p).read().strip()}")
        except Exception as e:
            hb(f"{p}: unreadable ({e})")

    SNIP_GEMM = (
        "import numpy as np, time\n"
        "A=np.random.rand(2048,2048).astype(np.float32); B=np.random.rand(2048,2048).astype(np.float32)\n"
        "A@B\n"
        "t=time.perf_counter(); [A@B for _ in range(5)]; dt=(time.perf_counter()-t)/5\n"
        "print(f'sgemm tf={2*2048**3/dt/1e12:.3f} threads_env={__import__(\"os\").environ.get(\"OPENBLAS_NUM_THREADS\")}')\n")
    for env_extra in ({}, {"OPENBLAS_NUM_THREADS": "12"}, {"OPENBLAS_NUM_THREADS": "24"}):
        env = dict(os.environ); env.update(env_extra)
        r = subprocess.run(["/usr/bin/python3", "-c", SNIP_GEMM], capture_output=True, text=True, env=env, timeout=300)
        hb(f"gemm test env={env_extra}: rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[-200:]}")

    SNIP_F16 = (
        "import numpy as np, time, sys\n"
        "n=int(sys.argv[1])\n"
        "A=np.random.rand(n,n).astype(np.float16); B=np.random.rand(n,n).astype(np.float16)\n"
        "t=time.perf_counter(); C=A@B; dt=time.perf_counter()-t\n"
        "print(f'f16 matmul n={n} ok dt={dt:.1f}s tf={2*n**3/dt/1e12:.4f}')\n")
    for n in (512, 2048):
        r = subprocess.run(["/usr/bin/python3", "-c", SNIP_F16, str(n)], capture_output=True, text=True, timeout=900)
        hb(f"f16 test n={n}: rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[-200:]}")
    hb("DIAG DONE")
finally:
    activity("done")
