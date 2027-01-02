import subprocess, os, sys, glob

def run(cmd, timeout=120):
    print(f"$ {cmd}", flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + (r.stderr or "")
        print(out[:6000], flush=True)
        print(f"[rc={r.returncode}]", flush=True)
    except subprocess.TimeoutExpired:
        print("[TIMEOUT]", flush=True)

print("=== FP8 HAMMER RECON ===", flush=True)
run("uname -a; cat /opt/rocm/.info/version 2>/dev/null; hipconfig --version 2>/dev/null | head -2")
run("ls /opt/rocm/include/hipblaslt/ 2>/dev/null")
run("grep -o 'HIP_R_8F_E[0-9M]*' /opt/rocm/include/hip/hip_runtime_api.h 2>/dev/null | sort -u; "
    "grep -rn '8F_E4M3\\|8F_E5M2' /opt/rocm/include/hipblaslt/*.h* 2>/dev/null | head -5")
run("grep -o 'HIPBLASLT_MATMUL_DESC_[A-Z_]*SCALE[A-Z_]*' /opt/rocm/include/hipblaslt/hipblaslt.h | sort -u")
run("grep -o 'HIPBLASLT_MATMUL_DESC_SCALE_MODE_[A-Z0-9_]*' /opt/rocm/include/hipblaslt/*.h* | sort -u; "
    "grep -o 'VEC[0-9]*_UE8M0[A-Z0-9_]*' /opt/rocm/include/hipblaslt/*.h* | sort -u")
run("grep -o 'HIPBLASLT_MATRIX_LAYOUT_[A-Z_]*' /opt/rocm/include/hipblaslt/hipblaslt.h | sort -u | head -20")
run("hipcc --version | head -3; ls ~/top5pick/ ~/hipblaslt-override/ 2>/dev/null; ls -d ~/wave4-bench* ~/wave4_bench* 2>/dev/null; find ~ -maxdepth 2 -name 'wave4_bench*' 2>/dev/null")
run("ls ~/torch211-venv/bin/python 2>/dev/null && ~/torch211-venv/bin/python -c \"import torch; print(torch.__version__, torch.version.hip)\" 2>&1 | tail -2")
# Qwen4 (Qwen3-30B-A3B) config hunt
run("for d in /mnt/win-d/models /mnt/nvme-stage ~/models ~; do "
    "find $d -maxdepth 5 -iname '*qwen3-30b*' -o -maxdepth 5 -iname '*Qwen4*' 2>/dev/null | head -8; done")
run("find /mnt ~ -maxdepth 7 -name 'config.json' -path '*wen*' 2>/dev/null | head -5")
print("=== RECON DONE ===", flush=True)
