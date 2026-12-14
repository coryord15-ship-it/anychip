import subprocess

S = "/home/user/stage9-proof/lib-proof/build_tmp/LIB-PROOF/assembly/Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT1IztkP4a1oKeLE6nV9emzjTw3KpzMg01f65nXdL4qABc=.s"

def run(cmd, cap=6000):
    print("$ " + cmd, flush=True)
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    print(((p.stdout or "") + (p.stderr or ""))[:cap], flush=True)

print("heartbeat: map start", flush=True)
run(f"wc -l '{S}'; grep -n 'buffer_store' '{S}'")
run("head -30 ~/stage10-work/p5-dis.txt")
run("head -30 ~/stage10-work/real5-dis.txt")
run("grep -n 'Cijk' ~/stage10-work/p5-dis.txt | head -20")
run("grep -c 'buffer_store' ~/stage10-work/p5-dis.txt ~/stage10-work/real5-dis.txt")
run("diff <(head -200 ~/stage10-work/p5-dis.txt) <(head -200 ~/stage10-work/real5-dis.txt) | head -20; echo DIFFDONE")
print("heartbeat: map done", flush=True)
