import subprocess, os
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== navi31 file count/size:", flush=True)
print(run(f"find {L}/navi31 -type f | wc -l; du -sh {L}/navi31")[:200], flush=True)
print(run(f"rm -rf {L}/gfx1310 && cp -r {L}/navi31 {L}/gfx1310 && echo COPIED")[:100], flush=True)
print(run(f"cd {L}/gfx1310 && grep -rl 'gfx1100' . | xargs sed -i 's/gfx1100/gfx1310/g' && echo SED_DONE")[:100], flush=True)
print(run(f"cd {L}/gfx1310 && for f in $(find . -name '*gfx1100*'); do mv \"$f\" \"${{f//gfx1100/gfx1310}}\"; done; echo RENAMED")[:100], flush=True)
print("=== verify:", flush=True)
print(run(f"find {L}/gfx1310 -type f | wc -l; grep -rl 'gfx1100' {L}/gfx1310 | wc -l; grep -rl 'gfx1310' {L}/gfx1310 | wc -l")[:200], flush=True)
print(run(f"f=$(find {L}/gfx1310 -type f | head -1); echo $f; grep -n -m3 -E 'gfx1310|Device' \"$f\"")[:400], flush=True)
print("DONE_LOGIC_CLONE", flush=True)
