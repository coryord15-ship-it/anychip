import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; D=f"{W}/run-optiB"; LOG=f"{D}/OptiScaler.log"
TILE = r'''
import struct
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
w, h, pa = load('~/fsr-work/run-stock/stock.bmp')
_, _, pb = load('~/fsr-work/run-optiB/optiBP.bmp')
GX, GY = 12, 6
print('tile mean-abs-diff grid (stock vs optiBP), cols x rows of %dx%d px' % (w//GX, h//GY))
best = (0, -1, -1)
for gy in range(GY):
    row = []
    for gx in range(GX):
        s = 0; n = 0
        for yy in range(gy*(h//GY), (gy+1)*(h//GY), 6):
            for xx in range(gx*(w//GX), (gx+1)*(w//GX), 6):
                a = pa(xx, yy); b = pb(xx, yy)
                s += abs(a[0]-b[0]) + abs(a[1]-b[1]) + abs(a[2]-b[2]); n += 3
        v = s/max(n,1); row.append(v)
        if v > best[0]: best = (v, gx, gy)
    print(' '.join('%5.1f' % v for v in row))
print('MAXDIFF tile gx=%d gy=%d val=%.1f' % (best[1], best[2], best[0]))
'''
open(f"{W}/host/tile.py","w").write(TILE)
sec("OPTISCALER LOG: model/int8/create lines")
print(run(f"grep -anE 'model|Model|Lite|INT8|Int8|i8|CreateContext|Fsr4|FSR4|support|Support' {LOG} | head -55"))
sec("OPTISCALER LOG: last 20 lines")
print(run(f"tail -20 {LOG}"))
sec("TILE DIFF stock vs optiBP (watermark locator)")
print(run(f"python3 {W}/host/tile.py"))
print("[done] fsr-optilog", flush=True)
import time; time.sleep(10)
