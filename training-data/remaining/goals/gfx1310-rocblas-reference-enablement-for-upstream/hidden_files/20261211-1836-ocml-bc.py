import subprocess
def run(cmd, timeout=90):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
BC = "~/rocdevlib-staging-install/amdgcn/bitcode"
print("=== ocml bitcode files:", flush=True)
print(run(f"ls {BC} | grep -i ocml")[:500], flush=True)
NM = "~/llvm-staging-install/bin/llvm-nm"
print("=== __ocml_log_f32 in 1310 ocml bitcode:", flush=True)
print(run(f"for f in {BC}/ocml*.bc; do echo \"$f:\"; {NM} \"$f\" 2>/dev/null | grep -c '__ocml_log_f32\\|__ocml_log2_f32\\|__ocml_exp10_f32'; done")[:600], flush=True)
print("DONE_OCML_BC", flush=True)
