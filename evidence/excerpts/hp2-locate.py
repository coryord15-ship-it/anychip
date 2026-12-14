import subprocess, sys

def run(cmd):
    print("$ " + cmd, flush=True)
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    out = (p.stdout or "") + (p.stderr or "")
    print(out[:6000], flush=True)

print("heartbeat: locate start", flush=True)
run("ls -lt ~ | head -40")
run("find ~ -maxdepth 3 -type d \\( -iname '*stage10*' -o -iname '*proof5*' \\) 2>/dev/null")
run("find ~ -maxdepth 4 -iname '*proof5*' 2>/dev/null | head -50")
run("find ~ -maxdepth 4 -type f \\( -iname '*.s' -o -iname '*disasm*' -o -iname '*dump*' -o -iname '*objdump*' \\) -mtime -2 2>/dev/null | head -80")
run("find ~/stage9-proof -maxdepth 3 2>/dev/null | head -100")
print("heartbeat: locate done", flush=True)
