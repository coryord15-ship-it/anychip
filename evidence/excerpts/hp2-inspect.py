import subprocess

def run(cmd, cap=6000):
    print("$ " + cmd, flush=True)
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    print(((p.stdout or "") + (p.stderr or ""))[:cap], flush=True)

print("heartbeat: inspect start", flush=True)
run("ls -lt ~/stage10-work/")
run("wc -l ~/stage10-work/proof5-dis.txt; ls -la ~/stage10-work/proof5-dis.txt ~/stage10-work/proof5.dat")
run("find ~/stage9-proof/lib-proof5 ~/stage9-proof/lib-proof ~/stage9-proof/lib-proof6 -name '*.s' 2>/dev/null | head -30")
run("grep -c 'buffer_store' ~/stage10-work/proof5-dis.txt; grep -n 'buffer_store' ~/stage10-work/proof5-dis.txt | head -40")
print("heartbeat: inspect done", flush=True)
