import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
def stream(cmd, t=300, env=None):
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
W="~/fsr-work"; D=f"{W}/run-optiE"
sec("FRESH EXE (external-memory extensions) INTO run-optiE")
print(run(f"cp {W}/host/fsrhost.exe {D}/fsrhost.exe && rm -f {D}/OptiScaler.log {D}/optiE.bmp && ls -la {D}/fsrhost.exe"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_BEFORE_DONE"))
sec("OPTI E2 RUN (fsr31_12 + UpscalerIndex 0 + force INT8 Lite)")
stream(f"cd {D} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiE\\amd_fidelityfx_vk.dll' optiE2 auto 'Z:\\home\\cory\\fsr-work\\run-optiE\\optiE2.bmp' 0x731f '5700 XT' dxgi.dll", t=300,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
sec("OPTI E2 LOG: key lines")
print(run(f"grep -anE 'Creating new|InitFSR|Evaluate|BaseInit|external|External|adapter|Adapter|Description|5700|NAVI|fallback|Fallback|failed|Failed|\\[E\\]|\\[W\\]' {D}/OptiScaler.log 2>/dev/null | grep -avE 'hkIsSupported|Hook' | head -35; echo LOGE2_DONE"))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_AFTER_DONE"))
print("[done] fsr-optiE2", flush=True)
time.sleep(10)
