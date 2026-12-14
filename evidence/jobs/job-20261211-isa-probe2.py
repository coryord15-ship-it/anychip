import subprocess, os
def run(cmd, timeout=180):
    try:
        p=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
A="/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co"
OD="/opt/rocm/llvm/bin/llvm-objdump"
print("V1_OFFLOADING_D:", run(f"{OD} --offloading -d {A} 2>&1 | head -25"), flush=True)
print("V2_EXTRACT:", run(f"mkdir -p /tmp/isa-x && cd /tmp/isa-x && /opt/rocm/bin/roc-obj-extract {A} 2>&1 | head -10; ls -lh /tmp/isa-x | head -10"), flush=True)
print("V3_PACKAGER:", run(f"/opt/rocm/llvm/bin/clang-offload-packager --help 2>&1 | head -20"), flush=True)
print("DONE_PROBE2", flush=True)
