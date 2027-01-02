import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
H = "~/llvm-staging-install/lib/clang/24/include/__clang_hip_libdevice_declares.h"
print("=== decl lines:", flush=True)
print(run(f"grep -n '__ocml_log_f32\\|__ocml_log2_f32\\|__ocml_log10_f32\\|__ocml_exp10_f32\\|__ocml_log1p_f32' {H}")[:700], flush=True)
print("=== guards in header (first 60 lines):", flush=True)
print(run(f"sed -n '1,60p' {H}")[:2100], flush=True)
print("DONE_OCML_DECL", flush=True)
