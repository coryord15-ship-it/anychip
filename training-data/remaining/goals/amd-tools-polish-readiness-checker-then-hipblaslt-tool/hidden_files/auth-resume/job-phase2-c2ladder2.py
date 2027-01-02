#!/usr/bin/env python3
"""C2 fit ladder #2: the binding constraint is the 5700's TOTAL share
(weights + KV + compute), not the expert count alone — ladder the
tensor-split ratio down (5,1 / 4,1 / 6,1) at moe 34/30 until the
split loads cleanly on both cards.
"""
import os, subprocess

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

ctl_p = "/sys/bus/pci/devices/0000:07:00.0/power/control"
run_p = "/sys/bus/pci/devices/0000:07:00.0/power/runtime_status"
if open(ctl_p).read().strip() != "on":
    os.system(f"echo on | sudo -n tee {ctl_p} >/dev/null")
    os.system("echo on | sudo -n tee "
              "/sys/bus/pci/devices/0000:07:00.1/power/control "
              ">/dev/null")
print(f"5700 guard: runtime={open(run_p).read().strip()}", flush=True)

for split, moe in (("5,1", 34), ("5,1", 30), ("4,1", 34),
                   ("6,1", 30), ("6,1", 34)):
    p = subprocess.run(
        f"{LLAMA}/llama-cli -m {MODEL} -ngl 99 --split-mode layer "
        f"--tensor-split {split} --n-cpu-moe {moe} "
        "-p 'The city of Paris is the capital of France. The city of "
        "Berlin is the capital of' -n 16 --temp 0 --seed 1234 "
        "--no-warmup", shell=True, env=env, capture_output=True,
        text=True, timeout=1200)
    ok = p.returncode == 0
    print(f"split {split} moe {moe}: rc={p.returncode} "
          f"{'FIT' if ok else 'no'}", flush=True)
    if not ok:
        for line in (p.stderr + p.stdout).splitlines():
            if "failed to allocate" in line or "out of memory" in line:
                print("   ", line.strip()[:180], flush=True)
                break
    if ok:
        open("/mnt/nvme-stage/auth-work/phase2/c2_fit.txt", "w").write(
            f"{split} {moe}\n")
        break
print("=== done ===")
