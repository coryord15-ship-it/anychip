#!/usr/bin/env python3
"""Battery session 3 — recon: box state, staged builds, devices."""
import os, subprocess, time
def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

beat("recon start")
rc, out = sh("hostname; uname -r; date")
print(out, flush=True)
rc, out = sh("rocm-smi --showuse --showmemuse --showperflevel 2>&1 | head -30")
print("ROCM-SMI:\n", out, flush=True)
rc, out = sh("rocm-smi --showpids 2>&1 | head -15")
print("PIDS:\n", out, flush=True)
rc, out = sh("ls ~/fp8-2000-run-zb/ 2>&1; echo ---C1---; ls ~/fp8-2000-run-zb/c1_vulkan/ 2>&1; echo ---C7---; ls ~/fp8-2000-run-zb/c7_igpu/ 2>&1")
print(out, flush=True)
rc, out = sh("ls ~/battery-out/ | head -40; echo ---; ls ~/battery-out/s2 2>/dev/null | head")
print("BATTERY-OUT:\n", out, flush=True)
rc, out = sh("ls -la /mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/ 2>&1 | head -5; ls ~/anychip-suite/refs 2>&1 | head -3")
print(out, flush=True)
rc, out = sh("vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverName|apiVersion' | head -20; glslangValidator --version | head -2; spirv-dis --version 2>&1 | head -2")
print("VK:\n", out, flush=True)
rc, out = sh("rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -20")
print("ROCminfo:\n", out, flush=True)
rc, out = sh("cat /sys/class/drm/card1/device/hwmon/hwmon7/freq1_input 2>&1; sudo -n rocm-smi --setperflevel high 2>&1; rocm-smi --showperflevel 2>&1 | grep -i perf; sudo -n rocm-smi --setperflevel auto 2>&1")
print("PERFLEVEL test:\n", out, flush=True)
beat("recon done")
