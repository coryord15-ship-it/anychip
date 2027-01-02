import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
NEW = "~/llvm-staging-install/lib/clang/24/include/__clang_hip_libdevice_declares.h"
print("=== staging header: log/exp10 lines:", flush=True)
print(run(f"grep -n 'log\\|exp10' {NEW} | head -20")[:1200], flush=True)
print("=== staging header total __ocml decls:", flush=True)
print(run(f"grep -c '__ocml' {NEW}")[:100], flush=True)
OLD = run("ls /opt/rocm-7.2.4/lib/clang/*/include/__clang_hip_libdevice_declares.h | head -1")
print("=== stock header: " + OLD, flush=True)
print(run(f"grep -n '__ocml_log_f32\\|__ocml_log2_f32\\|__ocml_exp10_f32' {OLD} | head -6; grep -c '__ocml' {OLD}")[:700], flush=True)
print("DONE_OCML_CMP", flush=True)
