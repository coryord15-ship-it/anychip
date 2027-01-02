import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
VENV = "~/src/rocblas-gfx1310-build/virtualenv/bin/python3"
rc, out = run(f"{VENV} -c \""
  "from Tensile.Common import globalParameters as gp; "
  "print('SUPP_HAS_1310:', (13,1,0) in gp['SupportedISA']); "
  "from Tensile.AsmCaps import getAsmCaps; "
  "c = getAsmCaps(); "
  "print('CAPS_HAS_1310:', (13,1,0) in c); "
  "print('CAPS_1310_SUPP:', c.get((13,1,0), {}).get('SupportedISA')); "
  "print('CAPS_1201_SUPP:', c.get((12,0,1), {}).get('SupportedISA'))\"", timeout=120)
print("STATE_CHECK:\n" + out[-600:], flush=True)
TC = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile/bin/TensileCreateLibrary"
LOGIC = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
ENV = "export PATH=~/rocm-staging-root/bin:$PATH; export ROCM_VERSION=7.2.53211; "
rc, out = run(f"{ENV} timeout 240 {VENV} {TC} --merge-files --separate-architectures --lazy-library-loading --no-short-file-names --verbose=0 --code-object-version=V5 --cxx-compiler=~/rocm-staging-root/bin/amdclang++ --library-format=msgpack --architecture=gfx1310 --no-enumerate {LOGIC} /tmp/probe-buildflags HIP > /tmp/probe-buildflags.log 2>&1; echo RC=$?; head -12 /tmp/probe-buildflags.log", timeout=280)
print("BUILD_FLAGS_VERBATIM:\n" + out[:1200], flush=True)
print("DONE_PROBE_DIFF", flush=True)
