import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
def stream(cmd, t=420, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, bufsize=1)
    start = time.time(); killed = False
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if time.time() - start > t:
                p.kill(); killed = True; break
    finally:
        try: rc = p.wait(timeout=15)
        except Exception: p.kill(); rc = p.wait()
    print(f"STREAM_RC {rc} killed_by_stream_timeout={killed}", flush=True)
W="~/fsr-work"
sec("LEFTOVER WINE/HOST PROCESSES")
print(run("ps -eo pid,etime,comm | grep -iE 'wine|fsrhost' | grep -v grep || echo NONE_FOUND"))
sec("KILL LEFTOVERS (wineserver -k, exact-comm pkills)")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>&1; sleep 2; pkill -x wineserver; pkill -x wine-preloader; pkill -x fsrhost.exe; sleep 1; ps -eo pid,etime,comm | grep -iE 'wine|fsrhost' | grep -v grep || echo ALL_CLEAR"))
sec("AMDGPU DMESG TAIL")
print(run("sudo -n dmesg 2>/dev/null | tail -60 | grep -iE 'amdgpu|ring|timeout|hang|reset|navi' | tail -15 || echo NO_DMESG_ACCESS_OR_NO_MATCHES"))
sec("POWER RECHECK")
print(run("cat /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control"))
sec("WINE SMOKE")
print(run(f"WINEPREFIX={W}/pfx WINEDEBUG=-all DISPLAY= timeout 120 {W}/proton-ge/files/bin/wine cmd /c echo WINE_OK 2>&1 | tail -3", t=150))
sec("HOST BASELINE RERUN (streamed, stock, auto)")
stream(f"cd {W}/run-stock && timeout 400 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-stock\\amd_fidelityfx_loader_vk.dll' stock auto 'Z:\\home\\cory\\fsr-work\\run-stock\\stock.bmp'", t=420,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all", "DISPLAY": ""})
sec("RUN DIR AFTER")
print(run(f"ls -la {W}/run-stock/ | grep -E 'bmp|total'"))
print("[done] fsr-diag-rerun", flush=True)
time.sleep(10)
