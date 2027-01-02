#!/usr/bin/env python3
"""C2 fit ladder: at --n-cpu-moe 30 the 5700 (ROCm1, 8 GB) was handed a
9.69 GB buffer and every load failed (verbatim in Drop 11). Find the
rung where the C2 split loads cleanly on both cards. Also deletes the
contaminated C2__baseline.json (bench-only numbers from the failed
config) so the real C2 eval re-runs.
"""
import os, re, subprocess, time

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
STALE = "/mnt/nvme-stage/auth-work/phase2/results/C2__baseline.json"
if os.path.exists(STALE):
    os.remove(STALE)
    print("removed contaminated C2__baseline.json", flush=True)

env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

# 5700 power guard
ctl_p = "/sys/bus/pci/devices/0000:07:00.0/power/control"
run_p = "/sys/bus/pci/devices/0000:07:00.0/power/runtime_status"
ctl = open(ctl_p).read().strip()
if ctl != "on":
    os.system(f"echo on | sudo -n tee {ctl_p} >/dev/null")
    os.system("echo on | sudo -n tee "
              "/sys/bus/pci/devices/0000:07:00.1/power/control "
              ">/dev/null")
print(f"5700 guard: control={open(ctl_p).read().strip()} "
      f"runtime={open(run_p).read().strip()}", flush=True)

for moe in (34, 36, 38, 40):
    p = subprocess.run(
        f"{LLAMA}/llama-cli -m {MODEL} -ngl 99 --split-mode layer "
        f"--tensor-split 2,1 --n-cpu-moe {moe} "
        "-p 'The city of Paris is the capital of France. The city of "
        "Berlin is the capital of' -n 16 --temp 0 --seed 1234 "
        "--no-warmup", shell=True, env=env, capture_output=True,
        text=True, timeout=1200)
    ok = p.returncode == 0
    print(f"moe {moe}: rc={p.returncode} {'FIT' if ok else 'no'}",
          flush=True)
    if not ok:
        for line in (p.stderr + p.stdout).splitlines():
            if "failed to allocate" in line or "out of memory" in line:
                print("   ", line.strip()[:180], flush=True)
    if ok:
        open("/mnt/nvme-stage/auth-work/phase2/c2_moe.txt", "w").write(
            str(moe) + "\n")
        break
print("=== done ===")
