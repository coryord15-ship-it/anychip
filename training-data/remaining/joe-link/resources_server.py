#!/usr/bin/env python3
# Resources page for Windows Joe Link - stdlib only, separate port so the
# job agent never restarts for this. DXGI for GPU names/VRAM, PDH counters
# (typeperf) for which process is using each card.
import ctypes, json, re, subprocess, threading, time, urllib.request
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8801
dxgi = ctypes.WinDLL("dxgi.dll"); ole32 = ctypes.WinDLL("ole32.dll"); k32 = ctypes.WinDLL("kernel32.dll")

class GUID(ctypes.Structure):
    _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD), ("d4", ctypes.c_ubyte*8)]
def guid(s):
    g = GUID(); ole32.CLSIDFromString(ctypes.c_wchar_p(s), ctypes.byref(g)); return g
IID_FACTORY1 = guid("{770AAE78-F26F-4DBA-A829-253C83D1B387}")
IID_ADAPTER3 = guid("{645967A4-1392-4310-A798-8053CE3E93FD}")

class LUID(ctypes.Structure):
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.LONG)]
class DESC1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar*128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT), ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID), ("Flags", wintypes.UINT)]
class VMEM(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_ulonglong), ("CurrentUsage", ctypes.c_ulonglong),
                ("AvailableForReservation", ctypes.c_ulonglong), ("CurrentReservation", ctypes.c_ulonglong)]

def vtbl(obj, i, restype, *args):
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *args)(table[i])
def release(o):
    if o: vtbl(o, 2, wintypes.ULONG)(o)

def gpus():
    fac = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(IID_FACTORY1), ctypes.byref(fac)) != 0: return []
    out = []
    try:
        i = 0
        while True:
            ad = ctypes.c_void_p()
            hr = vtbl(fac, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(fac, i, ctypes.byref(ad))
            if hr != 0 or not ad: break
            i += 1
            d = DESC1()
            vtbl(ad, 10, ctypes.c_long, ctypes.POINTER(DESC1))(ad, ctypes.byref(d))
            used = None
            a3 = ctypes.c_void_p()
            if vtbl(ad, 0, ctypes.c_long, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))(ad, ctypes.byref(IID_ADAPTER3), ctypes.byref(a3)) == 0 and a3:
                v = VMEM()
                # QueryVideoMemoryInfo(node, segment=0 local, out) vtable 14
                if vtbl(a3, 14, ctypes.c_long, wintypes.UINT, ctypes.c_int, ctypes.POINTER(VMEM))(a3, 0, 0, ctypes.byref(v)) == 0:
                    used = v.CurrentUsage
                release(a3)
            if not (d.Flags & 2):  # skip software adapter
                out.append({"name": d.Description, "vram_total": d.DedicatedVideoMemory,
                            "shared_total": d.SharedSystemMemory, "vram_used": used,
                            "luid": f"0x{d.AdapterLuid.high & 0xffffffff:08X}_0x{d.AdapterLuid.low:08X}"})
            release(ad)
    finally: release(fac)
    return out

class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
def ram():
    m = MEMSTAT(); m.dwLength = ctypes.sizeof(m); k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"total": m.ullTotalPhys, "avail": m.ullAvailPhys, "load": m.dwMemoryLoad}

_cpu = [None, None]
def cpu():
    idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
    k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    now = (idle.value, kern.value + user.value); prev = _cpu[0]; _cpu[0] = now
    if prev and now[1] > prev[1]:
        _cpu[1] = round(100 * (1 - (now[0]-prev[0])/(now[1]-prev[1])))
    return _cpu[1]

_procs = {"at": 0, "by_luid": {}, "mem": {}}
def proc_thread():
    while True:
        try:
            r = subprocess.run(["typeperf", r"\GPU Engine(*)\Utilization Percentage", "-sc", "1"],
                               capture_output=True, text=True, timeout=20, creationflags=0x08000000)
            lines = [l for l in r.stdout.splitlines() if l.startswith('"')]
            if len(lines) >= 2:
                heads = [h.strip('"') for h in lines[0].split('","')]
                vals = [v.strip('"') for v in lines[1].split('","')]
                agg = {}
                for h, v in zip(heads[1:], vals[1:]):
                    m = re.search(r"pid_(\d+).*luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)", h)
                    try: val = float(v)
                    except ValueError: continue
                    if m and val > 0.5:
                        k = (m.group(2).upper().replace("0X", "0x"), int(m.group(1)))
                        agg[k] = agg.get(k, 0) + val
                names = {}
                if agg:
                    t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=15, creationflags=0x08000000)
                    for l in t.stdout.splitlines():
                        p = [x.strip('"') for x in l.split('","')]
                        if len(p) > 1 and p[1].isdigit(): names[int(p[1])] = p[0]
                by = {}
                for (luid, pid), val in agg.items():
                    by.setdefault(luid, []).append({"name": names.get(pid, f"pid {pid}"), "pid": pid, "pct": round(val, 1)})
                for luid in by: by[luid] = sorted(by[luid], key=lambda x: -x["pct"])[:4]
                _procs.update(at=time.time(), by_luid=by)
            r = subprocess.run(["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-sc", "1"],
                               capture_output=True, text=True, timeout=20, creationflags=0x08000000)
            lines = [l for l in r.stdout.splitlines() if l.startswith('"')]
            if len(lines) >= 2:
                heads = [h.strip('"') for h in lines[0].split('","')]
                vals = [v.strip('"') for v in lines[1].split('","')]
                mem = {}
                for h, v in zip(heads[1:], vals[1:]):
                    m = re.search(r"luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)", h)
                    try: val = float(v)
                    except ValueError: continue
                    if m: mem[m.group(1).upper().replace("0X", "0x")] = int(val)
                _procs["mem"] = mem
        except Exception: pass
        time.sleep(4)

def data():
    job = None; queue = []
    try:
        s = json.loads(urllib.request.urlopen("http://127.0.0.1:8799/status", timeout=3).read())
        job, queue = s.get("current_job"), s.get("queue") or []
    except Exception: job = "agent not answering"
    gs = gpus()
    for g in gs:
        g["processes"] = _procs["by_luid"].get(g["luid"], [])
        if g["luid"] in _procs["mem"]: g["vram_used"] = _procs["mem"][g["luid"]]
    return {"time": time.strftime("%I:%M:%S %p"), "gpus": gs, "ram": ram(), "cpu": cpu(),
            "job": job, "queue": queue}

PAGE = """<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>JOE LINK — RESOURCES</title>
<style>:root{--bg:#07090d;--s:#10141d;--b:#263045;--t:#f8fafc;--m:#94a3b8;--c:#38bdf8;--g:#22c55e;--a:#f59e0b;--r:#ef4444}
*{box-sizing:border-box;margin:0}body{background:var(--bg);color:var(--t);font-family:-apple-system,"Segoe UI",Roboto,sans-serif;padding:16px;max-width:1000px;margin:auto}
h1{font-size:1.2rem;letter-spacing:.06em;color:#cbd5e1}header{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid var(--b);padding-bottom:12px;margin-bottom:16px}
a{color:var(--c);font-weight:700}.card{background:var(--s);border:2px solid var(--b);border-radius:14px;padding:18px;margin-bottom:14px}
.name{font-size:1.3rem;font-weight:800}.big{font-size:clamp(2.4rem,9vw,4rem);font-weight:900;line-height:1.05}
.sub{color:var(--m);font-size:1.05rem;font-weight:600}.bar{height:22px;background:#1e293b;border-radius:8px;overflow:hidden;margin:10px 0}
.fill{height:100%;background:var(--g);transition:width .5s}.procs{margin-top:8px;font-size:1.1rem;line-height:1.6}
.procs b{color:var(--c)}#job{font-size:1.25rem;font-weight:800;word-break:break-word}.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:640px){.row{grid-template-columns:1fr}}</style></head><body>
<header><h1>JOE LINK — RESOURCES</h1><a href="http://<tailscale-ip>:8799/watch">jobs →</a></header>
<div class=card><div class=sub>CURRENT JOB</div><div id=job>…</div><div class=sub id=q></div></div>
<div id=gpus></div>
<div class=row><div class=card><div class=sub>RAM</div><div class=big id=ram>…</div><div class=bar><div class=fill id=rambar></div></div><div class=sub id=ramsub></div></div>
<div class=card><div class=sub>CPU</div><div class=big id=cpu>…</div><div class=bar><div class=fill id=cpubar></div></div><div class=sub>Ryzen 9 9900X3D · 12 cores</div></div></div>
<div class=sub id=t></div>
<script>
const GB=b=>b==null?'?':(b/1073741824).toFixed(1);
const col=p=>p>90?'var(--r)':p>70?'var(--a)':'var(--g)';
async function tick(){try{const d=await(await fetch('/data')).json();
document.getElementById('job').textContent=d.job||'IDLE — no job running';
document.getElementById('q').textContent=d.queue.length?('queued: '+d.queue.join(', ')):'queue empty';
document.getElementById('gpus').innerHTML=d.gpus.map(g=>{
 const tot=g.vram_total||g.shared_total,p=g.vram_used!=null&&tot?Math.min(100,100*g.vram_used/tot):0;
 const label=g.vram_total?'GB VRAM':'GB (shared, iGPU)';
 return `<div class=card><div class=name>${g.name}</div>
 <div class=big>${GB(g.vram_used)} <span class=sub>/ ${GB(tot)} ${label}</span></div>
 <div class=bar><div class=fill style="width:${p}%;background:${col(p)}"></div></div>
 <div class=procs>${g.processes.length?g.processes.map(x=>`<b>${x.name}</b> ${x.pct}%`).join('<br>'):'<span class=sub>no GPU work right now</span>'}</div></div>`}).join('');
const used=d.ram.total-d.ram.avail,p=100*used/d.ram.total;
document.getElementById('ram').innerHTML=GB(used)+' <span class=sub>/ '+GB(d.ram.total)+' GB</span>';
const rb=document.getElementById('rambar');rb.style.width=p+'%';rb.style.background=col(p);
document.getElementById('ramsub').textContent=GB(d.ram.avail)+' GB free';
document.getElementById('cpu').textContent=(d.cpu==null?'…':d.cpu+'%');
const cb=document.getElementById('cpubar');cb.style.width=(d.cpu||0)+'%';cb.style.background=col(d.cpu||0);
document.getElementById('t').textContent='live · '+d.time+' · refreshes every 2 seconds';
}catch(e){document.getElementById('t').textContent='not answering — retrying'}}
tick();setInterval(tick,2000);
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] == "/data":
            body, ct = json.dumps(data()).encode(), "application/json"
        else:
            body, ct = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

if __name__ == "__main__":
    threading.Thread(target=proc_thread, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
