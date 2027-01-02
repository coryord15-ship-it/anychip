import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
INS = "~/rocblas-gfx1310-install/lib/rocblas/library/gfx1310"
print("=== gfx1310 library dir contents:", flush=True)
print(run(f"ls -la {INS}/ | head -16; du -sh {INS}")[:1300], flush=True)
WT = "~/src/rocm-libraries-1310"
print("=== worktree git status (short):", flush=True)
print(run(f"cd {WT} && git status --short | head -30; git status --short | wc -l")[:1500], flush=True)
print("=== worktree diffstat (tracked):", flush=True)
print(run(f"cd {WT} && git diff --stat | tail -8")[:700], flush=True)
print("DONE_FINAL_VERIFY", flush=True)
