import subprocess, time
def run(c,t=120):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
for i in range(40):
    w=run("curl -s http://127.0.0.1:8799/watch | grep -c 'FSR ON 5700 XT'")
    print("try",i,"fsr_count",w, flush=True)
    if w and int(w.splitlines()[-1])>=1: break
    time.sleep(15)
print("=== watch checks ===")
print(run("curl -s http://127.0.0.1:8799/watch > /tmp/w.html; echo FSR:; grep -c 'FSR ON 5700 XT' /tmp/w.html; echo QTIP:; grep -c 'Q-TIP 2026 TESTS' /tmp/w.html; echo TABID:; grep -o 'id=\"tabOptFsr\"' /tmp/w.html; echo QTIPID:; grep -c 'tabOptQtip' /tmp/w.html; echo SCENE:; grep -c 'SCENE PILOT' /tmp/w.html; echo PULLBACK:; grep -c '>PULLBACK<' /tmp/w.html"))
print("=== opt/fsr ===")
print(run("curl -s http://127.0.0.1:8799/opt/fsr | head -c 600; echo"))
print("=== waiter log tail ===")
print(run("tail -6 ~/joe-link/restart-waiter.log"))
print("[done] fsr-verifytab")
print("HOLD",flush=True); time.sleep(15)
