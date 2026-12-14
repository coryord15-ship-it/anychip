import subprocess

S = "/home/user/stage9-proof/lib-proof/build_tmp/LIB-PROOF/assembly/Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT1IztkP4a1oKeLE6nV9emzjTw3KpzMg01f65nXdL4qABc=.s"
P = "/home/user/stage10-work/p5-dis.txt"

def run(cmd, cap=3000):
    print("$ " + cmd, flush=True)
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    print(((p.stdout or "") + (p.stderr or ""))[:cap], flush=True)

print("heartbeat: extract start", flush=True)
run(f"sed -n '2067,2243p' '{S}' > ~/stage10-work/hp2-excerpt-g.txt; wc -lc ~/stage10-work/hp2-excerpt-g.txt")
run(f"sed -n '1990,2283p' {P} | sed 's|//.*$||; s/[[:space:]]*$//' > ~/stage10-work/hp2-excerpt-p.txt; wc -lc ~/stage10-work/hp2-excerpt-p.txt")
run("sha256sum ~/stage10-work/hp2-excerpt-g.txt ~/stage10-work/hp2-excerpt-p.txt")
run("grep -c 'buffer_store' ~/stage10-work/hp2-excerpt-g.txt ~/stage10-work/hp2-excerpt-p.txt")
print("heartbeat: extract done", flush=True)
