#!/usr/bin/env python3
"""Phase 2 recon: remount win-c (read-only), locate the Qwen4 GGUF
shards, the proven llama.cpp build's binaries, gguf-py, and check
NVMe free space for the F16 scratch + Q8_0 derivatives."""
import subprocess, os

os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== remount win-c ro ===")
print(sh("sudo -n mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c 2>&1; echo rc=$?"))
print("=== Qwen4 GGUF ===")
print(sh("ls -la ~/.lmstudio/models/unsloth/ 2>&1; "
         "find ~/.lmstudio/models -iname '*Qwen3-30B*' -o -iname '*35B*' -o -iname '*Qwen4*' 2>/dev/null | head"))
print(sh("find ~/.lmstudio/models -name '*.gguf' 2>/dev/null | head -20"))
print("=== llama build ===")
print(sh("ls ~/src/ 2>/dev/null; find ~ -maxdepth 4 -name 'llama-quantize' -o -maxdepth 4 -name 'llama-perplexity' 2>/dev/null | head"))
print("=== gguf-py ===")
print(sh("find ~/src -maxdepth 3 -name 'gguf-py' -o -maxdepth 3 -name 'gguf' -type d 2>/dev/null | head; "
         "~/torch1201-venv/bin/python -c 'import gguf; print(\"gguf import OK\", gguf.__file__)' 2>&1 | head -2"))
print("=== nvme free ===")
print(sh("df -h /mnt/nvme-stage | tail -1; du -sh /mnt/nvme-stage/auth-work/damaged 2>/dev/null"))
print("=== power 5700 (context) ===")
print(sh("cat /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.0/power/runtime_status"))
print("=== done ===")
