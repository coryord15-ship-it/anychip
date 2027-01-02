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
W="~/fsr-work"; SB="~/src/FidelityFX-SDK/Kits/FidelityFX/signedbin"; F=f"{W}/run-optiF"
TILE2 = r'''
import struct, sys
def load(path):
    d = open(path,'rb').read()
    off = struct.unpack_from('<I', d, 10)[0]
    w = struct.unpack_from('<i', d, 18)[0]; h = struct.unpack_from('<i', d, 22)[0]
    rb = (w*3 + 3) & ~3
    def px(x, ytop):
        y = h - 1 - ytop
        i = off + y*rb + x*3
        return d[i], d[i+1], d[i+2]
    return w, h, px
w, h, pa = load(sys.argv[1]); _, _, pb = load(sys.argv[2])
s = 0; n = 0; mx = 0
for yy in range(0, h, 3):
    for xx in range(0, w, 3):
        a = pa(xx, yy); b = pb(xx, yy)
        dd = abs(a[0]-b[0]) + abs(a[1]-b[1]) + abs(a[2]-b[2])
        s += dd; n += 3; mx = max(mx, dd)
print(f'DIFF {sys.argv[1]} vs {sys.argv[2]}: meanabs={s/max(n,1):.3f} maxsample={mx}')
'''
open(f"{W}/host/tile2.py","w").write(TILE2)
sec("BUILD run-optiF (OptiScaler preload + STOCK loader/provider)")
print(run(f"rm -rf {F} && mkdir -p {F} && cp {W}/host/fsrhost.exe {F}/ && cp {W}/run-optiB/OptiScaler.dll {F}/ && cp {W}/run-optiB/OptiScaler.dll {F}/dxgi.dll && cp {W}/run-optiB/OptiScaler.ini {F}/ && cp {SB}/amd_fidelityfx_loader_vk.dll {SB}/amd_fidelityfx_upscaler_vk.dll {F}/ && ls {F}"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_BEFORE_DONE"))
sec("RUN F1: stock provider + OptiScaler hooks, EXPLICIT version override 4.1.2")
stream(f"cd {F} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiF\\amd_fidelityfx_loader_vk.dll' optiF1 17700776140664213506 'Z:\\home\\cory\\fsr-work\\run-optiF\\optiF1.bmp' 0x731f '5700 XT' dxgi.dll", t=300,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
print(run(f"cp {F}/OptiScaler.log {F}/logF1.txt 2>/dev/null; grep -anE 'HookCreateModel|hkIsSupported|CreateModel|model|Model' {F}/logF1.txt 2>/dev/null | head -18; echo LOGF1_DONE"))
sec("RUN F2: same setup, auto version (control)")
stream(f"cd {F} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiF\\amd_fidelityfx_loader_vk.dll' optiF2 auto 'Z:\\home\\cory\\fsr-work\\run-optiF\\optiF2.bmp' 0x731f '5700 XT' dxgi.dll", t=300,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
sec("OUTPUT DIFFS vs stock FSR3.1.6 baseline")
print(run(f"python3 {W}/host/tile2.py {W}/run-stock/stock.bmp {F}/optiF1.bmp; python3 {W}/host/tile2.py {W}/run-stock/stock.bmp {F}/optiF2.bmp"))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_AFTER_DONE"))
print("[done] fsr-optiF", flush=True)
time.sleep(10)
