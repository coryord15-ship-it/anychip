#!/usr/bin/env python3
"""C2 probe 3: rpc-dual's own llama-cli, direct split across both
cards (this build was made for the pair; hip-mgr segfaults on the
5700 and its cli has RPC disabled)."""
import os, subprocess
os.nice(10)
RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"

ctl_p = "/sys/bus/pci/devices/0000:07:00.0/power/control"
run_p = "/sys/bus/pci/devices/0000:07:00.0/power/runtime_status"
if open(ctl_p).read().strip() != "on":
    os.system(f"echo on | sudo -n tee {ctl_p} >/dev/null")
    os.system("echo on | sudo -n tee "
              "/sys/bus/pci/devices/0000:07:00.1/power/control "
              ">/dev/null")
print(f"5700 guard: runtime={open(run_p).read().strip()}", flush=True)

env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = "~/rocblas-gfx1010-install/lib:" + RPC + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(
    f"{RPC}/llama-cli -m {MODEL} -ngl 99 --split-mode layer "
    "--tensor-split 2,1 --n-cpu-moe 34 --ctx-size 512 "
    "-p 'The city of Paris is the capital of France. The city of "
    "Berlin is the capital of' -n 16 --temp 0 --seed 1234 --no-warmup",
    shell=True, env=env, capture_output=True, text=True, timeout=1200)
print(f"direct split rc={p.returncode}", flush=True)
blob = p.stderr + "\n" + p.stdout
for line in blob.splitlines():
    low = line.lower()
    if any(k in low for k in ("failed", "out of memory", "offload",
                              "generation:", "error")):
        print("   ", line.strip()[:200], flush=True)
print("=== done ===")
