import subprocess, time
def run(c,t=120):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
for i in range(40):
    w=run("curl -s http://127.0.0.1:8799/watch | grep -c 'VULKAN COMPARISON'")
    print("try",i,"vulkan_count",w)
    if w and int(w.splitlines()[-1])>=1: break
    time.sleep(15)
print("=== watch checks ===")
print(run("curl -s http://127.0.0.1:8799/watch > /tmp/w.html; grep -c 'VULKAN COMPARISON' /tmp/w.html; grep -c 'CHAMPION PROFILE' /tmp/w.html; grep -o 'id=\"tabOptVulkan\"' /tmp/w.html; grep -c 'tabOptChampion' /tmp/w.html"))
print("=== opt/vulkan ===")
print(run("curl -s http://127.0.0.1:8799/opt/vulkan | head -c 500; echo"))
print("=== waiter log tail ===")
print(run("tail -6 ~/joe-link/restart-waiter.log"))
print("[done] vulkan-verifytab")
print("HOLD",flush=True); time.sleep(15)
