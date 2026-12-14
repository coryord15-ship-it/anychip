import subprocess

S = "/home/user/stage9-proof/lib-proof/build_tmp/LIB-PROOF/assembly/Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT1IztkP4a1oKeLE6nV9emzjTw3KpzMg01f65nXdL4qABc=.s"

def run(cmd, cap=7000):
    print("$ " + cmd, flush=True)
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    print(((p.stdout or "") + (p.stderr or ""))[:cap], flush=True)

print("heartbeat: gmap start", flush=True)
run(f"grep -n 'label_GW\\|label_Summation_End\\|label_GSU' '{S}'")
print("heartbeat: gmap done", flush=True)
