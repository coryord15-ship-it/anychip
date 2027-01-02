import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
def stream(cmd, t=300, env=None, tail_chars=4500):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, bufsize=1)
    start = time.time(); killed = False; lines = []
    try:
        for line in p.stdout:
            lines.append(line)
            if time.time() - start > t:
                p.kill(); killed = True; break
    finally:
        try: rc = p.wait(timeout=15)
        except Exception: p.kill(); rc = p.wait()
    out = "".join(lines)
    print(out[-tail_chars:] if len(out) > tail_chars else out, flush=True)
    print(f"STREAM_RC {rc} killed_by_stream_timeout={killed} total_lines={len(lines)}", flush=True)
W="~/fsr-work"
sec("CLEAN LEFTOVERS")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; ps -eo pid,etime,comm | grep -iE 'wine|fsrhost' | grep -v grep || echo ALL_CLEAR"))
sec("NATIVE vulkaninfo --summary (timeout 60)")
print(run("timeout 60 vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverName|apiVersion' | head -12; echo NATIVE_RC=$?", t=90))
sec("COPY FRESH EXE")
print(run(f"cp {W}/host/fsrhost.exe {W}/run-stock/fsrhost.exe && ls -la {W}/run-stock/fsrhost.exe"))
sec("WINE RUN with WINEDEBUG=+vulkan (traced tail, timeout 240)")
stream(f"cd {W}/run-stock && timeout 240 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-stock\\amd_fidelityfx_loader_vk.dll' stock auto 'Z:\\home\\cory\\fsr-work\\run-stock\\stock.bmp'", t=260,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "+vulkan", "DISPLAY": ""})
print("[done] fsr-isolate", flush=True)
time.sleep(10)
