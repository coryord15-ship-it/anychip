import subprocess, time
def run(c,t=120):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
# wait for the restart waiter to have restarted the service (watch page serves new source)
for i in range(40):
    w=run("curl -s http://127.0.0.1:8799/watch | grep -c 'CHAMPION PROFILE'")
    print("try",i,"champion_count",w)
    if w and int(w.splitlines()[-1])>=1: break
    time.sleep(15)
print("=== watch checks ===")
print(run("curl -s http://127.0.0.1:8799/watch > /tmp/w.html; grep -c 'CHAMPION PROFILE' /tmp/w.html; grep -c 'MIGRAPHX' /tmp/w.html; grep -o 'id=\"tabOptChampion\"' /tmp/w.html; grep -c 'tabOptMigraphx' /tmp/w.html"))
print("=== opt/champion ===")
print(run("curl -s http://127.0.0.1:8799/opt/champion | head -c 600; echo"))
print("=== waiter log tail ===")
print(run("tail -6 ~/joe-link/restart-waiter.log"))
print("[done] verifytab")
print("HOLD",flush=True); time.sleep(15)
