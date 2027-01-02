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
W="~/fsr-work"
sec("VkOutput KEY + BUILD run-optiD (fsr31_12, update, force=3, watermark)")
print(run(f"grep -n '^VkOutput' {W}/run-optiB/OptiScaler.ini; rm -rf {W}/run-optiD && cp -r {W}/run-optiB {W}/run-optiD && sed -i 's/^VkOutput=auto/VkOutput=fsr31_12/' {W}/run-optiD/OptiScaler.ini && rm -f {W}/run-optiD/OptiScaler.log {W}/run-optiD/optiB.bmp {W}/run-optiD/optiB2.bmp {W}/run-optiD/optiBP.bmp && grep -E '^VkOutput=|^Fsr4Update=|^Fsr4ForceEnableInt8=|^Fsr4EnableWatermark=' {W}/run-optiD/OptiScaler.ini"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_BEFORE_DONE"))
D=f"{W}/run-optiD"
sec("OPTI D RUN (VKon12 FSR4 route, force INT8 Lite)")
stream(f"cd {D} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiD\\amd_fidelityfx_vk.dll' optiD auto 'Z:\\home\\cory\\fsr-work\\run-optiD\\optiD.bmp' 0x731f '5700 XT' dxgi.dll", t=300,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
sec("OPTI D LOG: feature creation + adapter + model lines")
print(run(f"grep -anE 'Creating new|Feature|adapter|Adapter|5700|9070|NAVI|model|Model|INT8|Lite|fallback|Fallback|failed|Failed|error' {D}/OptiScaler.log 2>/dev/null | grep -avE 'hkIsSupported|Hook' | head -35; echo LOGD_DONE"))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_AFTER_DONE"))
print("[done] fsr-optiD", flush=True)
time.sleep(10)
