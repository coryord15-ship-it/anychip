import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
CL = "~/rocm-staging-root/bin/clang++"
ASM = "v_fma_f32 v20, v21, v22, v23"
for label, cmd in [
  ("gfx1310 +wave64 (probe default)", f"printf '%s' '{ASM}' | {CL} -x assembler -target amdgcn-amdhsa -mcpu=gfx1310 -mwavefrontsize64 - -c -o /tmp/t1.o 2>&1; echo RC=$?"),
  ("gfx1310 no wave flag", f"printf '%s' '{ASM}' | {CL} -x assembler -target amdgcn-amdhsa -mcpu=gfx1310 - -c -o /tmp/t2.o 2>&1; echo RC=$?"),
  ("gfx1310 -mno-wavefrontsize64", f"printf '%s' '{ASM}' | {CL} -x assembler -target amdgcn-amdhsa -mcpu=gfx1310 -mno-wavefrontsize64 - -c -o /tmp/t3.o 2>&1; echo RC=$?"),
  ("gfx1201 +wave64 (control)", f"printf '%s' '{ASM}' | {CL} -x assembler -target amdgcn-amdhsa -mcpu=gfx1201 -mwavefrontsize64 - -c -o /tmp/t4.o 2>&1; echo RC=$?"),
]:
    rc, out = run(cmd)
    print(f"{label}: {out[:220]}", flush=True)
print("DONE_MANUAL_ASM", flush=True)
