import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== where config Assembler is built:", flush=True)
print(run(f"grep -n '\"Assembler\"\\|ROCmPath' {SP}/TensileCreateLibrary.py | head -10")[:900], flush=True)
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
TC = SP + "/bin/TensileCreateLibrary"
LOGIC = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
ENV = ("export PATH=~/rocm-staging-root/bin:$PATH; export ROCM_VERSION=7.2.53211; "
       "export ROCM_PATH=~/rocm-staging-root; ")
rc, out = run(f"{ENV} timeout 280 {VENV} {TC} --architecture=gfx1310 --verbose=1 --code-object-version=V5 --cxx-compiler=~/rocm-staging-root/bin/amdclang++ --library-format=msgpack --no-enumerate {LOGIC} /tmp/probe-rp1 HIP > /tmp/probe-rp1.log 2>&1; echo RC=$?", timeout=295)
print(out[-200:], flush=True)
print("=== rp1 key lines:", flush=True)
print(run("grep -aiE 'not supported|differ from cache|logic files|error|traceback|Generating' /tmp/probe-rp1.log | head -10")[:1200], flush=True)
print("=== rp1 tail:", flush=True)
print(run("tail -4 /tmp/probe-rp1.log")[:500], flush=True)
print("DONE_ROCM_PATH_PROBE", flush=True)
