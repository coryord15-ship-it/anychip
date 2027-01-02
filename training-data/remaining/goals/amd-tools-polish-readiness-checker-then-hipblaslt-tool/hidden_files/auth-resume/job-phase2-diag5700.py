#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== rocm-smi vram ===")
print(sh("rocm-smi --showmeminfo vram 2>&1 | grep -E 'GPU\\[|Used|Total' "
         "| head -20"))
print("=== rocm-smi pids ===")
print(sh("rocm-smi --showpids 2>&1 | head -15"))
print("=== ps llama/rpc ===")
print(sh("ps aux | grep -iE 'llama|rpc' | grep -v grep"))
print("=== 5700 power ===")
print(sh("cat /sys/bus/pci/devices/0000:07:00.0/power/control "
         "/sys/bus/pci/devices/0000:07:00.0/power/runtime_status"))
print("=== dmesg tail (amdgpu) ===")
print(sh("sudo -n dmesg 2>/dev/null | grep -iE 'amdgpu|5700|731f' | "
         "tail -8"))
print("=== done ===")
