import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print("=== orphan check (llama family) ===", flush=True)
print(run("pgrep -af 'llama|ggml-rpc' || echo NO_LLAMA_PROCS"), flush=True)
print("=== VRAM final ===", flush=True)
print(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"), flush=True)
print("=== worktree gfx1010 logic dir (must be only the 2 Stage 2 seed files) ===", flush=True)
print(run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010 -type f | sort; cd ~/src/rocm-libraries-1010lt && git status --porcelain -- projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/ | head"), flush=True)
print("=== stage3 artifacts preserved ===", flush=True)
print(run("ls ~/stage3/ ~/stage3-fp16/; du -sh ~/hipblaslt-gfx1010-install"), flush=True)
print("DONE_STAGE3_JOBZ", flush=True)
