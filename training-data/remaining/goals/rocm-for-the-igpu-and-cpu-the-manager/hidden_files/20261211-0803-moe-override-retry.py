#!/usr/bin/env python3
"""Retry of the 35B MoE bench on the iGPU under the gfx1030
override, this time streamed with heartbeats so nothing can
hang silently: bench output goes to a log, the parent prints
PROGRESS every 30 s, hard cap 540 s. Smaller bench
(-p 64 -n 16, -ngl 10). A completion = MoE math runs on the
iGPU under the override; a cap kill = it hangs, which is
also a reportable result."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
BENCH = "~/src/llama.cpp/build-hip-gfx1030/bin/llama-bench"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = os.path.join(WORK, "moe-ovr-bench.log")

env = dict(os.environ)
env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
env["HIP_VISIBLE_DEVICES"] = "2"

t0 = time.time()
with open(LOG, "w") as lf:
    p = subprocess.Popen(f"timeout 540 {BENCH} -m \"{MODEL}\" -ngl 10 -p 64 -n 16",
                         shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env)
    while p.poll() is None:
        el = time.time() - t0
        if el > 560:
            p.kill()
            break
        print(f"PROGRESS moe-ovr {int(el)}s", flush=True)
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
rc = p.returncode
print(f"BENCH_RC: {rc} elapsed={int(time.time()-t0)}s", flush=True)
try:
    txt = open(LOG).read()
    print("BENCH_LOG_TAIL: " + txt[-1200:].replace("\n", " | "), flush=True)
except Exception as e:
    print("LOG_READ_ERR", e, flush=True)
print("DONE_MOE_OVR_RETRY", flush=True)
