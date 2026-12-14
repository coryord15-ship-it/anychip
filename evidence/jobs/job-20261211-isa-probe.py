import subprocess
def run(cmd, timeout=120):
    try:
        p=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
A="/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co"
print("FILE:", run(f"file {A}; head -c 200 {A} | od -c | head -5"), flush=True)
print("TOOLS:", run("ls /opt/rocm/bin/ | grep -iE 'roc-obj|offload|objdump|extract'; ls /opt/rocm/llvm/bin/ | grep -iE 'offload|objdump|bundler'"), flush=True)
print("ROC_OBJ_LS:", run(f"/opt/rocm/bin/roc-obj-ls {A} 2>&1 | head -20; /opt/rocm/llvm/bin/llvm-objdump --help 2>&1 | grep -i offload"), flush=True)
print("DONE_PROBE", flush=True)
