#!/usr/bin/env python3
# Joe Link Resources page — LINUX side. Stdlib only, own port (8801) so the
# job agent never restarts for this. Jobs come live from the agent on
# 127.0.0.1:8799 (/watch-data + /ping); resources come from /proc and
# rocm-smi on this box. Sibling of the Windows resources_server.py (Dec 17).
import json, os, platform, re, shutil, subprocess, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8801
AGENT = "http://127.0.0.1:8799"

# ---------------------------------------------------------------- agent ---
def agent(path):
    try:
        return json.loads(urllib.request.urlopen(AGENT + path, timeout=4).read())
    except Exception:
        return None

# ------------------------------------------------------------------ cpu ---
_cpu_prev = [None, None]
def cpu_pct():
    try:
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        idle = parts[3] + parts[4]
        total = sum(parts)
        pi, pt = _cpu_prev
        _cpu_prev[0], _cpu_prev[1] = idle, total
        if pt is None or total == pt:
            return None
        return round(100.0 * (1 - (idle - pi) / (total - pt)), 1)
    except Exception:
        return None

def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "CPU"

# ------------------------------------------------------------------ mem ---
def mem():
    m = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                    m[k] = int(rest.split()[0]) * 1024
    except Exception:
        pass
    if not m.get("MemTotal"):
        return None
    total = m["MemTotal"]
    avail = m.get("MemAvailable", 0)
    out = {"total": total, "avail": avail,
           "load": round(100.0 * (total - avail) / total)}
    if m.get("SwapTotal"):
        out["swap_total"] = m["SwapTotal"]
        out["swap_free"] = m.get("SwapFree", 0)
    return out

# ----------------------------------------------------------------- gpus ---
def gpu_names():
    """rocminfo marketing names, CPU filtered out, in enumeration order."""
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True,
                             timeout=10).stdout
        names = [n.strip() for n in re.findall(r"Marketing Name:\s*(.+)", out)]
        return [n for n in names
                if "processor" not in n.lower() and "ryzen" not in n.lower()]
    except Exception:
        return []

def gpus():
    try:
        out = subprocess.run(
            ["rocm-smi", "--showuse", "--showtemp", "--showpower",
             "--showmeminfo", "vram", "--showfan", "--json"],
            capture_output=True, text=True, timeout=8).stdout
        cards = json.loads(out)
    except Exception as e:
        return [], f"rocm-smi unavailable: {e}"[:120]
    names = gpu_names()
    out = []
    for i, key in enumerate(sorted(cards)):
        c = cards[key]
        def num(*subs, exclude=()):
            for kk, vv in c.items():
                lk = kk.lower()
                if all(s in lk for s in subs) and not any(x in lk for x in exclude):
                    try:
                        return float(vv)
                    except Exception:
                        pass
            return None
        fan = None
        rpm = num("fan", "rpm")
        fpct = num("fan", "%")
        flevel = num("fan", "level")
        if rpm is not None:
            fan = f"{int(rpm)} RPM"
        elif fpct is not None:
            fan = f"{fpct:.0f}%"
        elif flevel is not None:
            fan = f"{round(100 * flevel / 255)}%"
        used = num("vram total used")
        total = num("vram total memory")
        out.append({
            "name": names[i] if i < len(names) else f"GPU {i}",
            "use_pct": num("gpu use") if num("gpu use") is not None else num("use (%)"),
            "temp_c": num("temperature", "edge") if num("temperature", "edge") is not None else num("temp"),
            "power_w": num("power", exclude=("cap", "limit")) if num("power", exclude=("cap", "limit")) is not None else num("power (w)"),
            "vram_used": int(used) if used else None,
            "vram_total": int(total) if total else None,
            "fan": fan,
        })
    return out, None

# ---------------------------------------------------------------- disks ---
def disks():
    cands = [("/", "System — Linux root")]
    try:
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and (parts[1].startswith("/mnt/")
                                        or parts[1].startswith("/media/")):
                    cands.append((parts[1].replace("\\040", " "),
                                  parts[1].replace("\\040", " ")))
    except Exception:
        pass
    out, seen = [], set()
    for path, label in cands:
        try:
            dev = os.stat(path).st_dev
            if dev in seen:
                continue
            seen.add(dev)
            u = shutil.disk_usage(path)
            out.append({"label": label, "path": path, "total": u.total,
                        "free": u.free,
                        "pct": round(100.0 * (u.total - u.free) / u.total, 1)})
        except Exception:
            pass
    return out[:6]

# ------------------------------------------------------------ case fans ---
def case_fans():
    """NCT6799 hwmon: tach + pwm. Hub-fed fans report 0 RPM — say so."""
    try:
        base = "/sys/class/hwmon"
        for hw in sorted(os.listdir(base)):
            try:
                with open(os.path.join(base, hw, "name")) as f:
                    if not f.read().strip().startswith("nct6"):
                        continue
            except Exception:
                continue
            d = os.path.join(base, hw)
            rpms, pwms = [], []
            for n in range(1, 8):
                try:
                    with open(os.path.join(d, f"fan{n}_input")) as f:
                        rpms.append(int(f.read().strip()))
                except Exception:
                    pass
                try:
                    with open(os.path.join(d, f"pwm{n}")) as f:
                        pwms.append(round(100 * int(f.read().strip()) / 255))
                except Exception:
                    pass
            if any(r > 0 for r in rpms):
                return {"readable": True,
                        "text": " · ".join(f"fan {i + 1}: {r} RPM"
                                           for i, r in enumerate(rpms) if r > 0)}
            txt = ("speed not readable on this box — the fans run through a "
                   "hub, so the board's tach lines read 0 RPM. Fan curves "
                   "live in BIOS / the Windows fan app.")
            if pwms:
                txt += (" Header settings right now: "
                        + ", ".join(f"ch{n + 1} {p}%" for n, p in enumerate(pwms))
                        + ".")
            return {"readable": False, "text": txt}
    except Exception:
        pass
    return {"readable": False,
            "text": "motherboard fan chip not readable from Linux."}

# ---------------------------------------------------------------- system --
def sysinfo():
    osname = platform.system()
    try:
        with open("/etc/os-release") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    osname = line.split("=", 1)[1].strip().strip('"')
                    break
    except Exception:
        pass
    up = None
    try:
        with open("/proc/uptime") as f:
            secs = int(float(f.read().split()[0]))
        d, rem = divmod(secs, 86400)
        h, rem = divmod(rem, 3600)
        up = (f"{d}d " if d else "") + f"{h}h {rem // 60}m"
    except Exception:
        pass
    return {"os": osname, "kernel": platform.release(),
            "host": platform.node(), "uptime": up}

# ----------------------------------------------------------------- data ---
_cache = {"t": 0, "data": None}
def data():
    now = time.time()
    if _cache["data"] is not None and now - _cache["t"] < 2:
        return _cache["data"]
    wd = agent("/watch-data") or {}
    gs, gerr = gpus()
    d = {"time": time.strftime("%I:%M:%S %p"),
         "job": wd.get("current_job"),
         "bars": wd.get("bars") or [],
         "queue": [i for i in (wd.get("queue") or {}).get("items", [])],
         "history": (wd.get("history") or [])[:8],
         "agent_down": wd == {},
         "cpu": {"model": cpu_model(), "cores": os.cpu_count(),
                 "pct": cpu_pct(),
                 "load": [round(x, 2) for x in os.getloadavg()]},
         "ram": mem(), "gpus": gs, "gpu_error": gerr,
         "disks": disks(), "sys": sysinfo(), "case_fans": case_fans()}
    _cache["t"], _cache["data"] = now, d
    return d

PAGE = """<!DOCTYPE html><html lang=en><head><meta charset=UTF-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>JOE LINK — RESOURCES (Linux)</title>
<style>:root{--bg:#07090d;--s:#10141d;--b:#263045;--t:#f8fafc;--m:#94a3b8;--c:#38bdf8;--g:#22c55e;--a:#f59e0b;--r:#ef4444}
*{box-sizing:border-box;margin:0}body{background:var(--bg);color:var(--t);font-family:-apple-system,"Segoe UI",Roboto,sans-serif;padding:16px;max-width:1000px;margin:auto}
h1{font-size:1.2rem;letter-spacing:.06em;color:#cbd5e1}header{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid var(--b);padding-bottom:12px;margin-bottom:16px}
a{color:var(--c);font-weight:700}.tabs{display:flex;gap:10px;margin-bottom:16px}
.tab{flex:1;background:var(--s);color:var(--t);border:2px solid var(--b);border-radius:12px;font-size:1.4rem;font-weight:800;padding:14px;cursor:pointer}
.tab.on{background:#164e63;border-color:var(--c)}
.card{background:var(--s);border:2px solid var(--b);border-radius:14px;padding:18px;margin-bottom:14px}
.name{font-size:1.3rem;font-weight:800}.big{font-size:clamp(2.4rem,9vw,4rem);font-weight:900;line-height:1.05}
.sub{color:var(--m);font-size:1.05rem;font-weight:600}.bar{height:22px;background:#1e293b;border-radius:8px;overflow:hidden;margin:10px 0}
.fill{height:100%;background:var(--g);transition:width .5s}.procs{margin-top:8px;font-size:1.1rem;line-height:1.6}
#job{font-size:1.25rem;font-weight:800;word-break:break-word}.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.hist{font-size:1.05rem;line-height:1.7;word-break:break-word}
@media(max-width:640px){.row{grid-template-columns:1fr}}</style></head><body>
<header><h1>JOE LINK — RESOURCES · LINUX</h1><a href="http://<tailscale-ip>:8799/watch">agent watch →</a></header>
<div class=tabs><button class=tab id=tabRes>RESOURCES</button><button class=tab id=tabJobs>JOBS</button></div>
<div id=pageRes>
<div id=gpus></div>
<div class=row><div class=card><div class=sub>RAM</div><div class=big id=ram>…</div><div class=bar><div class=fill id=rambar></div></div><div class=sub id=ramsub></div></div>
<div class=card><div class=sub>CPU</div><div class=big id=cpu>…</div><div class=bar><div class=fill id=cpubar></div></div><div class=sub id=cpusub></div></div></div>
<div id=disks></div>
<div class=card><div class=sub>CASE FANS</div><div class=procs id=casefans>…</div></div>
<div class=card><div class=sub>SYSTEM</div><div class=procs id=sys>…</div></div>
</div>
<div id=pageJobs style="display:none">
<div class=card><div class=sub>CURRENT JOB</div><div id=job>…</div><div class=sub id=q></div><div id=bars></div></div>
<div class=card><div class=sub>FINISHED (recent)</div><div class=hist id=hist></div></div>
</div>
<div class=sub id=t></div>
<script>
const GB=b=>b==null?'?':(b/1073741824).toFixed(1);
const col=p=>p>90?'var(--r)':p>70?'var(--a)':'var(--g)';
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let RES=true;
function show(res){RES=res;document.getElementById('pageRes').style.display=res?'block':'none';
document.getElementById('pageJobs').style.display=res?'none':'block';
document.getElementById('tabRes').className='tab'+(res?' on':'');
document.getElementById('tabJobs').className='tab'+(res?'':' on');
history.replaceState(null,'',res?'#resources':'#jobs');}
document.getElementById('tabRes').onclick=()=>show(true);
document.getElementById('tabJobs').onclick=()=>show(false);
show(location.hash!='#jobs');
async function tick(){try{const d=await(await fetch('/data')).json();
document.getElementById('job').textContent=d.agent_down?'agent not answering':(d.job||'IDLE — no job running');
document.getElementById('q').textContent=d.queue.length?('queued: '+d.queue.map(i=>i.name).join(', ')):'queue empty';
document.getElementById('bars').innerHTML=d.bars.map(b=>`<div class=procs>${esc(b.label)} — ${esc(b.value)}</div><div class=bar><div class=fill style="width:${Math.round(100*b.done/Math.max(1,b.total))}%"></div></div>`).join('');
document.getElementById('hist').innerHTML=d.history.length?d.history.map(h=>esc(h.job_id)+' — '+esc(h.state)).join('<br>'):'nothing finished yet';
document.getElementById('gpus').innerHTML=d.gpus.map(g=>{
 const p=g.vram_used!=null&&g.vram_total?Math.min(100,100*g.vram_used/g.vram_total):0;
 const meta=[g.use_pct!=null?'use '+g.use_pct+'%':null,g.temp_c!=null?g.temp_c+' °C':null,g.power_w!=null?g.power_w+' W':null,g.fan?('fan '+g.fan):'fan not reported'].filter(Boolean).join(' · ');
 return `<div class=card><div class=name>${esc(g.name)}</div>
 <div class=big>${GB(g.vram_used)} <span class=sub>/ ${GB(g.vram_total)} GB VRAM</span></div>
 <div class=bar><div class=fill style="width:${p}%;background:${col(p)}"></div></div>
 <div class=procs>${meta}</div></div>`}).join('')+(d.gpu_error?`<div class=card><div class=procs>${esc(d.gpu_error)}</div></div>`:'');
if(d.ram){const used=d.ram.total-d.ram.avail,p=d.ram.load;
document.getElementById('ram').innerHTML=GB(used)+' <span class=sub>/ '+GB(d.ram.total)+' GB</span>';
const rb=document.getElementById('rambar');rb.style.width=p+'%';rb.style.background=col(p);
document.getElementById('ramsub').textContent=GB(d.ram.avail)+' GB free'+(d.ram.swap_total?(' · swap '+GB(d.ram.swap_total-d.ram.swap_free)+' / '+GB(d.ram.swap_total)+' GB'):'');}
document.getElementById('cpu').textContent=(d.cpu.pct==null?'…':d.cpu.pct+'%');
const cb=document.getElementById('cpubar');cb.style.width=(d.cpu.pct||0)+'%';cb.style.background=col(d.cpu.pct||0);
document.getElementById('cpusub').textContent=d.cpu.model+' · '+d.cpu.cores+' threads · load '+d.cpu.load.join(' / ');
document.getElementById('disks').innerHTML=d.disks.map(x=>`<div class=card><div class=name>${esc(x.label)}</div><div class=big>${GB(x.free)} <span class=sub>GB free / ${GB(x.total)} GB</span></div><div class=bar><div class=fill style="width:${x.pct}%;background:${col(x.pct)}"></div></div></div>`).join('');
document.getElementById('casefans').textContent=d.case_fans.text;
document.getElementById('sys').innerHTML=esc(d.sys.os)+' · kernel '+esc(d.sys.kernel)+'<br>'+esc(d.sys.host)+' · up '+(d.sys.uptime||'?');
document.getElementById('t').textContent='live · '+d.time+' · refreshes every 3 seconds';
}catch(e){document.getElementById('t').textContent='not answering — retrying'}}
tick();setInterval(tick,3000);
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] == "/data":
            body, ct = json.dumps(data()).encode(), "application/json"
        else:
            body, ct = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
