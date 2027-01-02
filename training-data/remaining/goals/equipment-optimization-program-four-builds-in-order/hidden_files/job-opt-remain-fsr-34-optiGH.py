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
sec("BUILD run-optiG (fsr31 native, idx0) + run-optiH (fsr31 native, idx auto)")
print(run(f"for V in G H; do rm -rf {W}/run-opti$V; cp -r {W}/run-optiB {W}/run-opti$V; sed -i 's/^VulkanUpscaler=auto/VulkanUpscaler=fsr31/' {W}/run-opti$V/OptiScaler.ini; rm -f {W}/run-opti$V/OptiScaler.log {W}/run-opti$V/optiB.bmp {W}/run-opti$V/optiB2.bmp {W}/run-opti$V/optiBP.bmp; done; sed -i 's/^UpscalerIndex=auto/UpscalerIndex=0/' {W}/run-optiG/OptiScaler.ini; grep -E '^VulkanUpscaler=|^UpscalerIndex=' {W}/run-optiG/OptiScaler.ini {W}/run-optiH/OptiScaler.ini"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_BEFORE_DONE"))
for V in ["G", "H"]:
    D = f"{W}/run-opti{V}"
    sec(f"OPTI {V} RUN (fsr31 native VK)")
    stream(f"cd {D} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-opti{V}\\amd_fidelityfx_vk.dll' opti{V} auto 'Z:\\home\\cory\\fsr-work\\run-opti{V}\\opti{V}.bmp' 0x731f '5700 XT' dxgi.dll", t=300,
           env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
    print(run(f"grep -anE 'Creating new|FSR31Feature|Fsr31|FSR4|Fsr4|version|Version|failed|Failed|\\[E\\]' {D}/OptiScaler.log 2>/dev/null | grep -avE 'hkIsSupported|Hook|ini|CheckWorkingMode' | head -22; echo LOG{V}_DONE"))
sec("OUTPUT DIFFS")
print(run(f"python3 {W}/host/tile2.py {W}/run-stock/stock.bmp {W}/run-optiG/optiG.bmp; python3 {W}/host/tile2.py {W}/run-stock/stock.bmp {W}/run-optiH/optiH.bmp; python3 {W}/host/tile2.py {W}/run-optiB/optiBP.bmp {W}/run-optiG/optiG.bmp"))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_AFTER_DONE"))
print("[done] fsr-optiGH", flush=True)
time.sleep(10)
