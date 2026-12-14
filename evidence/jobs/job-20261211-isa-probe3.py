import subprocess
def run(cmd, timeout=180):
    try:
        p=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
A="/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co"
print("OBJDUMPS:", run("ls /opt/rocm*/lib/llvm/bin/llvm-objdump /opt/rocm*/llvm/bin/llvm-objdump /usr/lib/llvm-*/bin/llvm-objdump 2>/dev/null; for o in /opt/rocm/lib/llvm/bin/llvm-objdump /opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump; do [ -x $o ] && $o --version | head -2; done"), flush=True)
print("ROC_OBJ:", run("/opt/rocm/bin/roc-obj --help 2>&1 | head -30"), flush=True)
print("TRY_LIBLLVM:", run(f"/opt/rocm-7.2.4/lib/llvm/bin/llvm-objdump -d {A} 2>&1 | head -15"), flush=True)
print("DONE_PROBE3", flush=True)
