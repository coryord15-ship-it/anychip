# ==== AnyChip paper test T6: DRAM characterisation (CPU job, numpy).
# Sequential read/copy/write bandwidth over 256 MB fp32 arrays, a
# random-gather throughput/latency proxy, and a true pointer chase
# over a 256 MB buffer for loaded latency. All numbers are numpy-level
# measurements on the live Windows stack - labelled proxies where
# they are proxies. (The EXPO retest half of T6 needs a reboot into
# BIOS settings and Cory's call; it is not attempted.)
import json
import os
import time

import numpy as np

RESULTS = {"job": "anychip-t-dram", "measures": {}, "errors": []}
MB = 256
N = MB * 1024 * 1024 // 4


def bench(label, fn, reps=5):
    fn()
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    print("ANYCHIP T6 - DRAM CHARACTERISATION", flush=True)
    print(f"numpy {np.__version__}", flush=True)
    a = np.empty(N, dtype=np.float32)
    a.fill(1.5)
    b = np.empty(N, dtype=np.float32)
    total_bytes = N * 4

    dt = bench("read", lambda: a.sum())
    RESULTS["measures"]["seq_read_gb_s"] = total_bytes / dt / 1e9
    print(f"RESULT seq_read_gb_s={total_bytes / dt / 1e9:.2f}", flush=True)
    print("PROGRESS label=dram done=1 total=4 value=read", flush=True)

    dt = bench("copy", lambda: np.copyto(b, a))
    RESULTS["measures"]["copy_gb_s"] = 2 * total_bytes / dt / 1e9
    print(f"RESULT copy_gb_s={2 * total_bytes / dt / 1e9:.2f}", flush=True)
    print("PROGRESS label=dram done=2 total=4 value=copy", flush=True)

    dt = bench("write", lambda: b.fill(2.5))
    RESULTS["measures"]["write_gb_s"] = total_bytes / dt / 1e9
    print(f"RESULT write_gb_s={total_bytes / dt / 1e9:.2f}", flush=True)
    print("PROGRESS label=dram done=3 total=4 value=write", flush=True)

    rng = np.random.default_rng(11)
    idx = rng.integers(0, N, size=4_000_000, dtype=np.int64)
    dt = bench("gather", lambda: a[idx].sum(), reps=3)
    RESULTS["measures"]["random_gather_ns_per_access"] = dt / len(idx) * 1e9
    RESULTS["measures"]["random_gather_macc_s"] = len(idx) / dt / 1e6
    print(f"RESULT gather_ns={dt / len(idx) * 1e9:.1f}", flush=True)

    n32 = MB * 1024 * 1024 // 4
    order = np.arange(n32, dtype=np.int32)
    rng.shuffle(order)
    chain = np.empty(n32, dtype=np.int32)
    chain[order] = np.roll(order, -1)
    steps = 2_000_000
    cur = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        cur = int(chain[cur])
    dt = time.perf_counter() - t0
    RESULTS["measures"]["pointer_chase_256mb_ns_per_step"] = dt / steps * 1e9
    RESULTS["measures"]["pointer_chase_sink"] = cur
    print(f"RESULT chase_ns={dt / steps * 1e9:.1f}", flush=True)
    print("PROGRESS label=dram done=4 total=4 value=chase", flush=True)

    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-dram.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-T-DRAM DONE (status=done) ===", flush=True)


main()
