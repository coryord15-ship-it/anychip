import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job61.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== pristine tree ===")
emit(run("cd ~/src/rocm-libraries && git status --porcelain | head -5; git rev-parse --short HEAD"))
emit("=== worktree status + diff stat ===")
emit(run("cd ~/src/rocm-libraries-1010lt && git status --porcelain | head -20; git diff --stat | tail -8"))
emit("=== component file sanity ===")
emit(run("grep -n 'class ComputeStoreVgprs' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Components/ComputeStoreVgprs.py"))
emit("=== box state ===")
emit(run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' | head -3; pgrep -af 'llama|ggml' | head -3; echo PGREP_DONE"))
print("DONE_STAGE9_JOB61", flush=True)
