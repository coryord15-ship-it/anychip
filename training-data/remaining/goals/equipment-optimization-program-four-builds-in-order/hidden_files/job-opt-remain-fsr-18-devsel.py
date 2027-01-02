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
sec("CLEAN LEFTOVERS + POWER")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; for f in /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control; do echo on | sudo -n tee $f >/dev/null; done; cat /sys/bus/pci/devices/0000:07:00.0/power/control"))
sec("COPY FRESH EXE")
print(run(f"cp {W}/host/fsrhost.exe {W}/run-stock/fsrhost.exe && ls -la {W}/run-stock/fsrhost.exe"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -10; echo NET_BEFORE_DONE"))
sec("HOST RUN stock auto, DISPLAY inherited (blanking it hangs winevulkan in vkCreateInstance)")
stream(f"cd {W}/run-stock && timeout 400 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-stock\\amd_fidelityfx_loader_vk.dll' stock auto 'Z:\\home\\cory\\fsr-work\\run-stock\\stock.bmp'", t=420,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -10; echo NET_AFTER_DONE"))
sec("RUN DIR AFTER")
print(run(f"ls -la {W}/run-stock/ | grep -E 'bmp|total'"))
print("[done] fsr-devsel-run", flush=True)
time.sleep(10)
