import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
TC = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile/bin/TensileCreateLibrary"
LOGIC = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
ENV = "export PATH=~/rocm-staging-root/bin:$PATH; export ROCM_VERSION=7.2.53211; "
rc, out = run(f"{ENV} timeout 240 {VENV} {TC} --merge-files --separate-architectures --lazy-library-loading --no-short-file-names --verbose=2 --code-object-version=V5 --cxx-compiler=~/rocm-staging-root/bin/amdclang++ --library-format=msgpack --architecture=gfx1310 --no-enumerate {LOGIC} /tmp/probe-v2 HIP > /tmp/probe-v2.log 2>&1; echo RC=$?", timeout=280)
print(out[-200:], flush=True)
print("=== clue lines:", flush=True)
print(run("grep -aiE 'asmcaps|assembler|warn|cache|supportedisa|probing|detect' /tmp/probe-v2.log | head -20")[:1800], flush=True)
print("=== first 15 lines:", flush=True)
print(run("head -15 /tmp/probe-v2.log")[:900], flush=True)
print("DONE_VERBOSE_PROBE", flush=True)
