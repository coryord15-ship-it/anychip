import subprocess
def run(cmd, timeout=400):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired as e:
        return -99, ((e.stdout or b"").decode(errors="ignore") + (e.stderr or b"").decode(errors="ignore")) if isinstance(e.stdout, bytes) or isinstance(e.stderr, bytes) else "TIMEOUT"
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
TC = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile/bin/TensileCreateLibrary"
LOGIC = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
ENV = "export PATH=~/rocm-staging-root/bin:$PATH; export ROCM_VERSION=7.2.53211; "
for arch in ["gfx1201", "gfx1310"]:
    rc, out = run(f"{ENV} timeout 300 {VENV} {TC} --architecture={arch} --verbose=1 --code-object-version=V5 --cxx-compiler=~/rocm-staging-root/bin/amdclang++ --library-format=msgpack --no-enumerate {LOGIC} /tmp/tensile-probe-{arch} HIP 2>&1 | head -25", timeout=340)
    print(f"=== ARCH {arch} rc={rc}:\n" + out[:1100], flush=True)
print("DONE_TENSILE_PROBE1201", flush=True)
