import subprocess
def run(cmd, tail=3000):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-tail:] if len(out) > tail else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
run("ps aux | grep -E 'llama|ggml-rpc' | grep -v grep | head; echo '--- procs above (empty=clean) ---'; rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' ")
run("cd ~/src/rocm-libraries && git status --porcelain | head; echo 'PRISTINE_STATUS_END (empty above = git-clean)'")
run("cd ~/src/rocm-libraries-1010lt && git status --porcelain | head -n 15; echo WORKTREE_STATUS_END")
run("ls -la ~/stage6-fp16-seed-nongsu/; du -sh ~/stage6-fp16-out-nongsu; ls -la ~/stage6_*.log ~/stage6_*_result.txt 2>/dev/null; du -sh ~/hipblaslt-gfx1010-install")
print("HEARTBEAT done", flush=True)
