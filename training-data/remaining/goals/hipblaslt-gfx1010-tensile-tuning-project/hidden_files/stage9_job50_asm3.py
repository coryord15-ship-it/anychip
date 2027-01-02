import subprocess, os
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job50.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== IndexError origin (table consumer) ===")
emit(run("grep -B2 'IndexError' ~/stage9-proof/createlib-sol2.log | head -8; grep -E 'File \"[^\"]+\", line' ~/stage9-proof/createlib-sol2.log | tail -4"))
emit("=== assemble sol3-edited .s standalone ===")
emit(run("S=$(ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*MT8v5Qs*.s); echo $S; /opt/rocm-7.2.4/bin/amdclang++ -x assembler --target=amdgcn-amd-amdhsa -mcode-object-version=4 -c -mcpu=gfx1010 -mno-wavefrontsize64 \"$S\" -o ~/stage9-proof/sol3-edited.o 2>&1 | head -5; echo ASM_EXIT=$?; ls -la ~/stage9-proof/sol3-edited.o 2>/dev/null"))
print("DONE_STAGE9_JOB50", flush=True)
