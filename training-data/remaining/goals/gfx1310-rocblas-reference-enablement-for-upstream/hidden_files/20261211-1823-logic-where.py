import subprocess
def run(cmd, timeout=240):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
RB = "~/src/rocm-libraries-1310/projects/rocblas"
print("=== Logic dirs in rocblas:", flush=True)
print(run(f"find {RB}/library -type d -name 'Logic' | head; find {RB}/library -type d -name 'asm_*' | head")[:700], flush=True)
print("=== files containing gfx1201 anywhere in rocblas tree:", flush=True)
print(run(f"grep -rl 'gfx1201' {RB} --include='*.yaml' --include='*.yml' 2>/dev/null | head -6; grep -rl 'gfx1201' {RB} --include='*.yaml' 2>/dev/null | wc -l", timeout=230)[:800], flush=True)
print("DONE_LOGIC_WHERE", flush=True)
