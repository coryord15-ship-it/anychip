import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
print("=== staging clang++ exists:", flush=True)
print(run("ls -la ~/rocm-staging-root/bin/clang++ ~/rocm-staging-root/bin/amdclang++ 2>&1 | head -3")[:300], flush=True)
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
TC = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile/bin/TensileCreateLibrary"
LOGIC = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
ENV = ("export PATH=~/rocm-staging-root/bin:$PATH; export ROCM_VERSION=7.2.53211; "
       "export TENSILE_ROCM_ASSEMBLER_PATH=~/rocm-staging-root/bin/clang++; ")
rc, out = run(f"{ENV} timeout 280 {VENV} {TC} --architecture=gfx1310 --verbose=1 --code-object-version=V5 --cxx-compiler=~/rocm-staging-root/bin/amdclang++ --library-format=msgpack --no-enumerate {LOGIC} /tmp/probe-asm1 HIP > /tmp/probe-asm1.log 2>&1; echo RC=$?", timeout=295)
print(out[-200:], flush=True)
print("=== probe-asm1 log key lines:", flush=True)
print(run("grep -aiE 'not supported|differ from cache|logic files|error|traceback' /tmp/probe-asm1.log | head -10")[:1200], flush=True)
print("=== tail:", flush=True)
print(run("tail -5 /tmp/probe-asm1.log")[:600], flush=True)
print("DONE_ASM_PROBE", flush=True)
