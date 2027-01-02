import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
L = "~/src/rocm-libraries-1310/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
print("=== any gfx120x mentions:", flush=True)
print(run(f"grep -rl 'gfx120' {L} | head -5; grep -rl 'gfx120' {L} | wc -l", timeout=110)[:700], flush=True)
print("=== one navi31 file head:", flush=True)
print(run(f"f=$(ls {L}/navi31/*.yaml 2>/dev/null | head -1); echo $f; head -12 \"$f\"")[:800], flush=True)
print("=== rp1 probe: logic files line:", flush=True)
print(run("grep -ai 'logic' /tmp/probe-rp1.log | head -5")[:500], flush=True)
print("DONE_LOGIC_FMT", flush=True)
