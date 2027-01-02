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
W="~/fsr-work"; O=f"{W}/optiscaler-0.9.5"
ASCII = r'''
import sys, struct
def load(path):
    d = open(path,'rb').read()
    off = struct.unpack_from('<I', d, 10)[0]
    w = struct.unpack_from('<i', d, 18)[0]; h = struct.unpack_from('<i', d, 22)[0]
    rb = (w*3 + 3) & ~3
    def px(x, ytop):
        y = h - 1 - ytop
        i = off + y*rb + x*3
        b, g, r = d[i], d[i+1], d[i+2]
        return (r*299 + g*587 + b*114) // 1000
    return w, h, px
def render(path, x0, cw, chh, cols, rows):
    w, h, px = load(path)
    bw, bh = cw//cols, chh//rows
    chars = ' .:-=+*#%@'
    energy = 0; prev = None
    out = []
    for ry in range(rows):
        line = ''
        for cx in range(cols):
            s = 0; n = 0
            for yy in range(ry*bh, (ry+1)*bh, 2):
                for xx in range(x0+cx*bw, x0+(cx+1)*bw, 2):
                    v = px(xx, yy); s += v; n += 1
                    if prev is not None: energy += abs(v - prev)
                    prev = v
            lum = s//max(n,1)
            line += chars[min(9, lum*10//256)]
        out.append(line)
    print(f'ASCII {path} crop x0={x0} {cw}x{chh} energy={energy}')
    print('\n'.join(out))
render(sys.argv[1], int(sys.argv[2]), 480, 80, 80, 16)
'''
open(f"{W}/host/ascii.py","w").write(ASCII)
sec("SETUP_LINUX.SH (install route hints)")
print(run(f"grep -nE 'amd_fidelityfx|OptiScaler\\.dll|dxgi|nvngx|cp |PROTON|WINE' {O}/setup_linux.sh | head -25"))
sec("BUILD RUN DIRS optiA (update only) / optiB (force=3) / optiC (force=1)")
print(run(f"""for V in A B C; do D={W}/run-opti$V; rm -rf $D; mkdir -p $D; cp {W}/host/fsrhost.exe $D/; cp {O}/OptiScaler.dll {O}/amd_fidelityfx_vk.dll {O}/amd_fidelityfx_upscaler_vk.dll {O}/amd_fidelityfx_upscaler_dx12.dll {O}/amd_fidelityfx_dx12.dll $D/; cp -r {O}/D3D12_Optiscaler $D/ 2>/dev/null; cp {O}/OptiScaler.ini $D/; sed -i 's/^Fsr4Update=auto/Fsr4Update=true/; s/^Fsr4EnableWatermark=auto/Fsr4EnableWatermark=true/; s/^LogToFile=auto/LogToFile=true/' $D/OptiScaler.ini; done; sed -i 's/^Fsr4ForceEnableInt8=auto/Fsr4ForceEnableInt8=3/' {W}/run-optiB/OptiScaler.ini; sed -i 's/^Fsr4ForceEnableInt8=auto/Fsr4ForceEnableInt8=1/' {W}/run-optiC/OptiScaler.ini; grep -H -E '^Fsr4Update=|^Fsr4ForceEnableInt8=|^Fsr4EnableWatermark=|^LogToFile=' {W}/run-optiA/OptiScaler.ini {W}/run-optiB/OptiScaler.ini {W}/run-optiC/OptiScaler.ini"""))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -10; echo NET_BEFORE_DONE"))
for V in ["A", "B", "C"]:
    sec(f"OPTI RUN {V} on 5700 XT")
    stream(f"cd {W}/run-opti{V} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-opti{V}\\amd_fidelityfx_vk.dll' opti{V} auto 'Z:\\home\\cory\\fsr-work\\run-opti{V}\\opti{V}.bmp'", t=300,
           env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
    print(run(f"ls {W}/run-opti{V}/*.log 2>/dev/null; grep -aiE 'fsr ?4|int8|i8|upscaler|provider|version' {W}/run-opti{V}/*.log 2>/dev/null | head -22; echo LOG_{V}_DONE"))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -10; echo NET_AFTER_DONE"))
sec("WATERMARK ASCII: stock control (top-left)")
print(run(f"python3 {W}/host/ascii.py {W}/run-stock/stock.bmp 0"))
sec("WATERMARK ASCII: optiB (top-left)")
print(run(f"python3 {W}/host/ascii.py {W}/run-optiB/optiB.bmp 0"))
print("[done] fsr-optiruns", flush=True)
time.sleep(10)
