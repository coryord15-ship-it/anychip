import subprocess

def run(cmd, cap=7000):
    print("$ " + cmd, flush=True)
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    print(((p.stdout or "") + (p.stderr or ""))[:cap], flush=True)

print("heartbeat: pmap start", flush=True)
run("wc -l ~/stage10-work/p5-dis.txt; grep -n 'buffer_store' ~/stage10-work/p5-dis.txt | awk -F: '{print $1}' | tr '\n' ' '")
run("grep -n 'label_GW\\|label_Summation\\|label_.*GlobalWrite\\|s_endpgm' ~/stage10-work/p5-dis.txt | head -60")
run("grep -n '^0000.*<label_' ~/stage10-work/p5-dis.txt | tail -40")
print("heartbeat: pmap done", flush=True)
