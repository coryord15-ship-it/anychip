#!/usr/bin/env python3
import subprocess, time
def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
beat("recon2")
print("GPUUSE:", sh("rocm-smi --showuse 2>&1 | grep -E 'GPU use|GPU\\[' | head -6"), flush=True)
print("ZB:", sh("ls ~/fp8-2000-run-zb/; echo ---C1---; ls ~/fp8-2000-run-zb/c1_vulkan/; echo ---C7---; ls ~/fp8-2000-run-zb/c7_igpu/"), flush=True)
print("BOUT:", sh("ls ~/battery-out/"), flush=True)
print("GGUF:", sh("ls -la /mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/ | head -4"), flush=True)
print("REFS-PC:", sh("ls ~/anychip-suite/refs 2>&1; ls ~/fp8-2000-run-zb/c4_vehicles/ ~/fp8-2000-run-zb/c5_mixedbatch/ ~/fp8-2000-run-zb/c2_fakequant/ 2>&1"), flush=True)
print("VKDEV0:", sh("vulkaninfo --summary 2>/dev/null | grep -B2 -A1 '9070' | head -8"), flush=True)
beat("recon2 done")
