import subprocess, time
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
BD = "~/src/rocblas-gfx1310-build"
ROOT = "~/rocm-staging-root"
env = f"export PATH={ROOT}/bin:$PATH; export ROCM_PATH={ROOT}; export ROCM_VERSION=7.2.53211; "
print(run(f"cd {BD} && {env} ninja install > {BD}/install.log 2>&1; echo INSTALL_RC=$?; tail -2 {BD}/install.log", timeout=600)[:400], flush=True)
INS = "~/rocblas-gfx1310-install"
print("=== installed rocblas library files:", flush=True)
print(run(f"ls {INS}/lib/rocblas/library/ 2>/dev/null | head -14; ls {INS}/lib/rocblas/library/ | wc -l")[:800], flush=True)
print("=== gfx1310-specific files:", flush=True)
print(run(f"ls {INS}/lib/rocblas/library/ | grep 1310")[:500], flush=True)
print("=== librocblas.so:", flush=True)
print(run(f"ls -la {INS}/lib/librocblas.so* | head -3")[:300], flush=True)
print("DONE_INSTALL_VERIFY", flush=True)
