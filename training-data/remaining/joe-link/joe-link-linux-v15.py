#!/usr/bin/env python3
"""Joe Link agent for Linux — v1.5 (v1.4 + download-manager surface).

Changes in 1.5:
  - /dl/* endpoints proxy to the Joe Link Download Manager daemon
    (joe_link_dlm.py, 127.0.0.1:8798): /dl/add, /dl/list, /dl/status,
    /dl/pause, /dl/resume, /dl/cancel. Downloads are DETACHED from the
    job slot — the daemon owns them; the agent only surfaces them.
  - /ping gains "dlm" (daemon counts by state, or null if the daemon
    is down); /watch-data gains "downloads" (fail-soft empty list).
  - The daemon is a separate process on purpose: agent restarts must
    never kill an in-flight download, and downloads must survive OS
    reboots via their manifests on the shared PROJECT drive.

Changes in 1.4:
  - /watch-data adds "process_tree": the running job's live sub-process
    tree (task-manager style — pid, name, CPU %, memory, runtime for every
    descendant of the job process, walked from /proc), plus
    "tree_truncated" when the list is capped.
  - PROGRESS lines gain an optional parent=<label> field; a bar with a
    parent renders indented under its parent bar on /watch.

Changes in 1.3:
  - Finished-job history is persisted to ~/joe-link/history.json (newest 20)
    and loaded at startup, so it survives agent restarts.
  - /watch-data adds queue_updated / queue_age_sec (queue.json freshness)
    and server_time; the /watch page labels idle plainly ("IDLE — no job
    running right now") and says when the queue list is stale/empty instead
    of implying the queue is finished.

Changes from 1.0:
  - Jobs run in their own process group (start_new_session=True).
  - POST /cancel kills the running job's whole process group
    (SIGTERM, then SIGKILL after 5 s). History state: "killed-cancel".
  - Stall watchdog: if the running job's output file does not grow for
    STALL_S seconds, the job is killed the same way.
    History state: "killed-stall". (Jobs must print PROGRESS lines
    during long phases — that is the standing contract.)
  - /status reports the recorded final state from history when finished.

Endpoints:
  GET  /ping        -> {"version", "current_job", "gpu"}
  POST /submit      -> JSON {"name": "...", "script": "<python source>"}
  POST /cancel      -> kill the running job (409 if none)
  GET  /status?id=  -> job state + output tail
  GET  /watch       -> live page (progress bars + queue + history)
  GET  /watch-data  -> JSON behind /watch
"""
import base64
import ipaddress
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import urllib.request as _urlreq


def _dlm(method, path, payload=None, timeout=10):
    """Call the download-manager daemon on loopback. Fail-soft: returns
    None when the daemon is down so the agent never breaks over it."""
    try:
        data = json.dumps(payload).encode() if payload is not None else None
        req = _urlreq.Request(DLM_BASE + path, data=data, method=method,
                              headers={"Content-Type": "application/json"})
        with _urlreq.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None

VERSION = "1.5-linux"
PORT = 8799
DLM_BASE = "http://127.0.0.1:8798"
HOME_JOE = os.path.expanduser("~/joe-link")
JOBS_DIR = os.path.join(HOME_JOE, "jobs")
QUEUE_JSON = os.path.join(HOME_JOE, "queue.json")
HISTORY_JSON = os.path.join(HOME_JOE, "history.json")
VENV_PY = os.path.expanduser("~/gpu-venv/bin/python")
JOB_CAP_S = 7200
STALL_S = 600

ALLOWED_NETS = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("127.0.0.0/8")]

_lock = threading.Lock()
_current = {"job_id": None, "started": None, "proc": None, "kill_reason": None, "budget": JOB_CAP_S}
_history = []  # finished jobs, newest first, max 20 (persisted to HISTORY_JSON)


def _now_id(name):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")[:48] or "job"
    return f"{stamp}-{slug}"


def _gpu_info():
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=10).stdout
        names = re.findall(r"Marketing Name:\s*(.+)", out)
        return names[:4] if names else ["rocminfo: no devices named"]
    except Exception as e:
        return [f"rocminfo unavailable: {e}"]


def _progress_bars(text):
    bars = {}
    for line in text.splitlines():
        m = re.match(r"PROGRESS label=(\S+)(?:\s+parent=(\S+))?\s+done=(\d+) total=(\d+) value=(.*)",
                     line.strip())
        if m:
            bar = {"label": m.group(1), "done": int(m.group(3)),
                   "total": int(m.group(4)), "value": m.group(5)[:120]}
            if m.group(2):
                bar["parent"] = m.group(2)
            bars[m.group(1)] = bar
    return list(bars.values())[:40]


_proc_prev = {}  # pid -> (utime+stime jiffies, wall time) for CPU deltas
_btime = [None]


def _boot_time():
    if _btime[0] is None:
        try:
            with open("/proc/stat") as f:
                for line in f:
                    if line.startswith("btime "):
                        _btime[0] = int(line.split()[1])
                        break
        except Exception:
            pass
    return _btime[0]


def _read_proc_stat(pid):
    """{"ppid", "name", "jiffies", "starttime"} for pid, or None if gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            raw = f.read().decode("utf-8", "replace")
        lp = raw.find("(")
        rp = raw.rfind(")")
        if lp < 0 or rp < 0:
            return None
        comm = raw[lp + 1:rp]
        fields = raw[rp + 2:].split()
        # fields[0] is state (field 3 overall); ppid is field 4 -> index 1,
        # utime field 14 -> index 11, stime field 15 -> index 12,
        # starttime field 22 -> index 19.
        return {"ppid": int(fields[1]), "name": comm[:40],
                "jiffies": int(fields[11]) + int(fields[12]),
                "starttime": int(fields[19])}
    except Exception:
        return None


def _process_tree(root_pid, cap=60):
    """Descendants of root_pid as a flat BFS list (parents before children).

    Returns (entries, truncated). Fully defensive: vanished processes and
    unreadable /proc entries are skipped, and any failure yields whatever
    was collected (possibly nothing) instead of raising.
    """
    entries = []
    truncated = False
    try:
        if not root_pid:
            return entries, truncated
        now = time.time()
        try:
            hz = os.sysconf("SC_CLK_TCK")
        except Exception:
            hz = 100
        btime = _boot_time()
        children = {}
        stats = {}
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            st = _read_proc_stat(pid)
            if st is None:
                continue
            stats[pid] = st
            children.setdefault(st["ppid"], []).append(pid)
        seen = set()
        order = []
        queue = [(root_pid, 0)]
        while queue:
            pid, depth = queue.pop(0)
            for child in sorted(children.get(pid, [])):
                if child in seen:
                    continue
                seen.add(child)
                order.append((child, depth + 1))
                queue.append((child, depth + 1))
        if len(order) > cap:
            truncated = True
            order = order[:cap]
        for pid, depth in order:
            st = stats.get(pid)
            if st is None:
                continue
            prev = _proc_prev.get(pid)
            cpu = 0.0
            if prev is not None and now > prev[1]:
                cpu = 100.0 * ((st["jiffies"] - prev[0]) / hz) / (now - prev[1])
            _proc_prev[pid] = (st["jiffies"], now)
            mem_mb = None
            try:
                with open(f"/proc/{pid}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            mem_mb = round(int(line.split()[1]) / 1024, 1)
                            break
            except Exception:
                pass
            elapsed = None
            if btime is not None:
                elapsed = max(0, round(now - (btime + st["starttime"] / hz)))
            entries.append({"pid": pid, "ppid": st["ppid"], "depth": depth,
                            "name": st["name"], "cpu_pct": round(cpu, 1),
                            "mem_mb": mem_mb, "elapsed_sec": elapsed})
        for pid in list(_proc_prev):
            if pid not in seen:
                del _proc_prev[pid]
    except Exception:
        pass
    return entries, truncated



_mon_cache = {"t": 0, "data": None}
_cpu_prev = [None, None]


def _cpu_pct():
    try:
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        idle = parts[3] + parts[4]
        total = sum(parts)
        prev_idle, prev_total = _cpu_prev
        _cpu_prev[0], _cpu_prev[1] = idle, total
        if prev_total is None or total == prev_total:
            return None
        return round(100.0 * (1 - (idle - prev_idle) / (total - prev_total)), 1)
    except Exception:
        return None


def _monitor():
    now = time.time()
    if _mon_cache["data"] is not None and now - _mon_cache["t"] < 4:
        return _mon_cache["data"]
    data = {"cpu_pct": _cpu_pct(), "mem": None, "gpus": []}
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = int(rest.split()[0])
        if mem:
            used = mem["MemTotal"] - mem.get("MemAvailable", 0)
            data["mem"] = {"used_gb": round(used / 1048576, 1),
                           "total_gb": round(mem["MemTotal"] / 1048576, 1),
                           "pct": round(100.0 * used / mem["MemTotal"], 1)}
    except Exception:
        pass
    try:
        out = subprocess.run(["rocm-smi", "--showuse", "--showtemp", "--showpower",
                              "--showmeminfo", "vram", "--json"],
                             capture_output=True, text=True, timeout=8).stdout
        cards = json.loads(out)
        for key in sorted(cards):
            c = cards[key]
            def num(*names):
                for n in names:
                    for kk, vv in c.items():
                        if n.lower() in kk.lower():
                            try:
                                return float(vv)
                            except Exception:
                                pass
                return None
            data["gpus"].append({
                "id": key,
                "use_pct": num("GPU use (%)", "use (%)"),
                "temp_c": num("Temperature (Sensor edge)", "edge"),
                "power_w": num("Socket Graphics Package Power", "Average Socket Power", "power (w)"),
                "vram_used_gb": (lambda v: round(v / 1073741824, 2) if v else None)(num("VRAM Total Used Memory")),
                "vram_total_gb": (lambda v: round(v / 1073741824, 2) if v else None)(num("VRAM Total Memory (B)", "VRAM Total Memory")),
            })
    except Exception as e:
        data["gpu_error"] = str(e)[:120]
    _mon_cache["t"] = now
    _mon_cache["data"] = data
    return data


def _load_queue():
    try:
        with open(QUEUE_JSON) as f:
            d = json.load(f)
        items = []
        for it in d.get("items", [])[:40]:
            if it.get("status") in ("done", "running", "building", "review", "blocked", "queued"):
                items.append({"name": str(it.get("name", ""))[:120],
                              "status": it["status"],
                              "note": str(it.get("note", ""))[:200]})
        return {"updated": str(d.get("updated", "")), "items": items}
    except Exception:
        return {"updated": "", "items": []}


def _save_history():
    try:
        with open(HISTORY_JSON, "w") as f:
            json.dump(_history[:20], f)
    except Exception:
        pass


def _load_history():
    try:
        with open(HISTORY_JSON) as f:
            saved = json.load(f)
        entries = []
        for h in saved:
            if isinstance(h, dict) and h.get("job_id"):
                entries.append({"job_id": str(h["job_id"]),
                                "state": str(h.get("state", "")),
                                "finished": str(h.get("finished", ""))})
        _history[:] = entries[:20]
    except Exception:
        pass


def _queue_meta():
    """(queue.json mtime as ISO, age in seconds) or (None, None) if absent."""
    try:
        mt = os.path.getmtime(QUEUE_JSON)
        return datetime.fromtimestamp(mt).isoformat(), round(time.time() - mt)
    except Exception:
        return None, None


def _kill_current(reason):
    """Kill the running job's process group. Returns the job_id or None."""
    with _lock:
        proc = _current["proc"]
        jid = _current["job_id"]
        if proc is None or proc.poll() is not None:
            return None
        if _current["kill_reason"] is None:
            _current["kill_reason"] = reason
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    return jid


def _watchdog(job_id, job_dir):
    out_path = os.path.join(job_dir, "output.txt")
    last_size = -1
    last_growth = time.time()
    while True:
        time.sleep(30)
        with _lock:
            if _current["job_id"] != job_id:
                return
        try:
            size = os.path.getsize(out_path)
        except Exception:
            size = last_size
        if size != last_size:
            last_size = size
            last_growth = time.time()
        elif time.time() - last_growth > STALL_S:
            _kill_current("stall")
            return


def _run_job(job_id, job_dir):
    out_path = os.path.join(job_dir, "output.txt")
    py = VENV_PY if os.path.exists(VENV_PY) else sys.executable
    with open(out_path, "w") as out:
        try:
            p = subprocess.Popen([py, os.path.join(job_dir, "job.py")],
                                 stdout=out, stderr=subprocess.STDOUT, cwd=job_dir,
                                 start_new_session=True)
            with _lock:
                _current["proc"] = p
            threading.Thread(target=_watchdog, args=(job_id, job_dir), daemon=True).start()
            try:
                rc = p.wait(timeout=_current.get("budget") or JOB_CAP_S)
                with _lock:
                    reason = _current["kill_reason"]
                if reason == "cancel":
                    state = "killed-cancel"
                elif reason == "stall":
                    state = "killed-stall"
                    out.write(f"\n[agent] killed: no output for {STALL_S}s (stall watchdog)\n")
                else:
                    state = "done" if rc == 0 else "failed"
            except subprocess.TimeoutExpired:
                with _lock:
                    _current["kill_reason"] = "timeout"
                _kill_current("timeout")
                state = "killed-timeout"
                out.write(f"\n[agent] killed at {_current.get('budget') or JOB_CAP_S}s budget cap\n")
        except Exception as e:
            state = "failed"
            out.write(f"\n[agent] launch error: {e}\n")
    with _lock:
        _current["job_id"] = None
        _current["started"] = None
        _current["proc"] = None
        _current["kill_reason"] = None
        _current["budget"] = JOB_CAP_S
        _history.insert(0, {"job_id": job_id, "state": state, "finished": datetime.now().isoformat()})
        del _history[20:]
        _save_history()


WATCH_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joe Link (Linux)</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;font-size:20px;margin:16px}
.bar{background:#333;border-radius:8px;margin:6px 0}.fill{background:#4caf50;height:26px;border-radius:8px}
.small{font-size:15px;color:#aaa}button{background:#a33;color:rgb(255,255,255);border:0;border-radius:8px;
font-size:18px;padding:8px 18px;margin:8px 0}
.tab{background:#333;color:#eee;border-radius:8px 8px 0 0;font-size:22px;padding:10px 26px;margin:0 4px 0 0}
.tab.on{background:#4caf50;color:#111}
.panel{background:#1a1a1a;border:1px solid #333;border-radius:10px;padding:12px;margin:10px 0}
pre{background:#000;color:#8f8;font-size:14px;padding:10px;border-radius:8px;white-space:pre-wrap;max-height:420px;overflow:auto}
h2{margin:4px 0}</style></head><body>
<h2>Joe Link — Linux</h2>
<div><button class="tab on" id="tabJobs">JOBS</button><button class="tab" id="tabMon">MONITOR</button></div>
<div id="pageJobs">
<div id="cur">loading…</div>
<button id="kill" style="display:none">KILL CURRENT JOB</button>
<div id="bars"></div>
<div id="tree"></div>
<h3>LIVE LOG</h3><pre id="log">(no job running)</pre>
<h3 id="qh">QUEUE</h3><div id="q"></div><h3>FINISHED</h3><div id="h"></div>
</div>
<div id="pageMon" style="display:none"><div id="mon">loading…</div></div>
<script>
let D=null;
function show(mon){document.getElementById('pageJobs').style.display=mon?'none':'block';
document.getElementById('pageMon').style.display=mon?'block':'none';
document.getElementById('tabJobs').className='tab'+(mon?'':' on');
document.getElementById('tabMon').className='tab'+(mon?' on':''); if(D) render();}
document.getElementById('tabJobs').onclick=()=>show(false);
document.getElementById('tabMon').onclick=()=>show(true);
function bar(pct,color){pct=Math.max(0,Math.min(100,pct||0));
 return '<div class="bar"><div class="fill" style="width:'+pct+'%;'+(color?'background:'+color:'')+'"></div></div>';}
function render(){let d=D; if(!d) return;
document.getElementById('cur').textContent = d.current_job ? ('RUNNING — '+d.current_job) : 'IDLE — no job running right now';
document.getElementById('kill').style.display = d.current_job ? 'block' : 'none';
let labels={}; d.bars.forEach(b=>labels[b.label]=1);
let rendered={}; let bh='';
function barHtml(b,ind){ return '<div style="margin-left:'+(ind||0)+'px">'+(ind?'↳ ':'')+b.label+' — '+b.value+bar(100*b.done/Math.max(1,b.total))+'</div>'; }
d.bars.filter(b=>!(b.parent&&labels[b.parent])).forEach(b=>{ bh+=barHtml(b,0); rendered[b.label]=1;
 d.bars.filter(c=>c.parent===b.label).forEach(c=>{ bh+=barHtml(c,28); rendered[c.label]=1; }); });
d.bars.forEach(b=>{ if(!rendered[b.label]) bh+=barHtml(b,0); });
document.getElementById('bars').innerHTML = bh;
let th='';
(d.process_tree||[]).forEach(p=>{ let el=p.elapsed_sec==null?'—':(p.elapsed_sec>=60?Math.floor(p.elapsed_sec/60)+'m '+(p.elapsed_sec%60)+'s':p.elapsed_sec+'s');
 th+='<div style="margin-left:'+(p.depth*26)+'px">▸ '+p.name+' <span class="small">pid '+p.pid+' · CPU '+(p.cpu_pct==null?'—':p.cpu_pct+'%')+' · MEM '+(p.mem_mb==null?'—':p.mem_mb+' MB')+' · '+el+'</span>'+bar(p.cpu_pct,'#42a5f5')+'</div>'; });
if(d.tree_truncated) th+='<div class="small">… process list truncated</div>';
document.getElementById('tree').innerHTML = th;
document.getElementById('log').textContent = d.log_tail || '(no job running)';
document.getElementById('qh').textContent = d.queue_updated ? ('QUEUE (updated '+d.queue_updated.replace('T',' ').slice(0,19)+')') : 'QUEUE (list not updated yet)';
document.getElementById('q').innerHTML = d.queue.items.length ? d.queue.items.map(i=>'<div>'+i.status.toUpperCase()+' — '+i.name+' <span class="small">'+i.note+'</span></div>').join('') : ((d.current_job || d.history.length) ? '<div>Queue list is empty right now — jobs are still running/finished above; the list refreshes with the next job.</div>' : '<div>Queue is empty.</div>');
document.getElementById('h').innerHTML = d.history.map(h=>'<div>'+h.job_id+' — '+h.state+(h.finished?' — finished '+h.finished.replace('T',' ').slice(0,19):'')+'</div>').join('');
let m=d.monitor||{}; let s='';
s+='<div class="panel"><h2>CPU '+(m.cpu_pct==null?'—':m.cpu_pct+'%')+'</h2>'+bar(m.cpu_pct)+'</div>';
if(m.mem) s+='<div class="panel"><h2>RAM '+m.mem.used_gb+' / '+m.mem.total_gb+' GB ('+m.mem.pct+'%)</h2>'+bar(m.mem.pct,'#42a5f5')+'</div>';
(m.gpus||[]).forEach((g,i)=>{ s+='<div class="panel"><h2>GPU '+i+' — '+(g.use_pct==null?'—':g.use_pct+'%')+'</h2>'+bar(g.use_pct,'#ef5350')
 +'<div>VRAM '+(g.vram_used_gb==null?'—':g.vram_used_gb)+' / '+(g.vram_total_gb==null?'—':g.vram_total_gb)+' GB</div>'
 +(g.vram_total_gb?bar(100*g.vram_used_gb/g.vram_total_gb,'#ab47bc'):'')
 +'<div>Temp '+(g.temp_c==null?'—':g.temp_c+' °C')+' &nbsp; Power '+(g.power_w==null?'—':g.power_w+' W')+'</div></div>';});
if(m.gpu_error) s+='<div class="small">GPU read error: '+m.gpu_error+'</div>';
document.getElementById('mon').innerHTML = s || 'no monitor data';}
async function tick(){try{D=await (await fetch('/watch-data')).json(); render();}catch(e){}}
document.getElementById('kill').onclick = async ()=>{ if(confirm('Kill the running job?')){ await fetch('/cancel',{method:'POST'}); tick(); } };
tick(); setInterval(tick, 3000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _allowed(self):
        try:
            ip = ipaddress.ip_address(self.client_address[0])
            return any(ip in n for n in ALLOWED_NETS)
        except Exception:
            return False

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed():
            return self._json({"error": "forbidden"}, 403)
        path = urlparse(self.path).path
        if path == "/ping":
            dlm = _dlm("GET", "/ping", timeout=4)
            return self._json({"version": VERSION, "current_job": _current["job_id"],
                               "gpu": _gpu_info(),
                               "dlm": (dlm or {}).get("counts") if dlm else None})
        if path == "/dl/list":
            out = _dlm("GET", "/dl/list")
            if out is None:
                return self._json({"error": "download manager unavailable"}, 503)
            return self._json(out)
        if path == "/dl/status":
            q = parse_qs(urlparse(self.path).query)
            jid = (q.get("id") or [""])[0]
            out = _dlm("GET", f"/dl/status?id={jid}")
            if out is None:
                return self._json({"error": "download manager unavailable"}, 503)
            return self._json(out)
        if path == "/watch":
            body = WATCH_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if path == "/watch-data":
            bars = []
            log_tail = ""
            if _current["job_id"]:
                try:
                    with open(os.path.join(JOBS_DIR, _current["job_id"], "output.txt")) as f:
                        txt = f.read()
                    bars = _progress_bars(txt)
                    log_tail = txt[-4000:]
                except Exception:
                    bars = []
            q_updated, q_age = _queue_meta()
            tree, tree_trunc = [], False
            proc = _current["proc"]
            if _current["job_id"] and proc is not None:
                try:
                    if proc.poll() is None:
                        tree, tree_trunc = _process_tree(proc.pid)
                except Exception:
                    tree, tree_trunc = [], False
            dl_list = _dlm("GET", "/dl/list", timeout=4) or {}
            return self._json({"current_job": _current["job_id"], "bars": bars,
                               "log_tail": log_tail, "monitor": _monitor(),
                               "downloads": dl_list.get("downloads", []),
                               "queue": _load_queue(), "history": _history,
                               "queue_updated": q_updated, "queue_age_sec": q_age,
                               "process_tree": tree, "tree_truncated": tree_trunc,
                               "server_time": datetime.now().isoformat()})
        if path == "/status":
            q = parse_qs(urlparse(self.path).query)
            jid = (q.get("id") or [""])[0]
            d = os.path.join(JOBS_DIR, jid)
            if not os.path.isdir(d):
                return self._json({"error": "no such job"}, 404)
            tail = ""
            try:
                with open(os.path.join(d, "output.txt")) as f:
                    tail = f.read()[-8000:]
            except Exception:
                pass
            if _current["job_id"] == jid:
                state = "running"
            else:
                state = "finished"
                for h in _history:
                    if h["job_id"] == jid:
                        state = h["state"]
                        break
            return self._json({"job_id": jid, "state": state, "output_tail": tail})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._allowed():
            return self._json({"error": "forbidden"}, 403)
        path = urlparse(self.path).path
        if path == "/cancel":
            jid = _kill_current("cancel")
            if jid is None:
                return self._json({"error": "no running job"}, 409)
            return self._json({"killed": jid})
        if path in ("/dl/add", "/dl/pause", "/dl/resume", "/dl/cancel"):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                return self._json({"error": f"bad request: {e}"}, 400)
            out = _dlm("POST", path, payload, timeout=30)
            if out is None:
                return self._json({"error": "download manager unavailable"}, 503)
            return self._json(out)
        if path != "/submit":
            return self._json({"error": "not found"}, 404)
        with _lock:
            if _current["job_id"]:
                return self._json({"error": "busy", "current_job": _current["job_id"]}, 409)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            script = req.get("script") or base64.b64decode(req.get("script_b64", "")).decode()
            assert script.strip(), "empty script"
        except Exception as e:
            return self._json({"error": f"bad request: {e}"}, 400)
        try:
            budget = int(req.get("budget") or JOB_CAP_S)
        except Exception:
            budget = JOB_CAP_S
        budget = max(60, min(JOB_CAP_S, budget))
        job_id = _now_id(str(req.get("name", "job")))
        job_dir = os.path.join(JOBS_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        with open(os.path.join(job_dir, "job.py"), "w") as f:
            f.write(script)
        with _lock:
            _current["job_id"] = job_id
            _current["started"] = time.time()
            _current["proc"] = None
            _current["kill_reason"] = None
            _current["budget"] = budget
        threading.Thread(target=_run_job, args=(job_id, job_dir), daemon=True).start()
        return self._json({"job_id": job_id, "state": "running"})


if __name__ == "__main__":
    os.makedirs(JOBS_DIR, exist_ok=True)
    _load_history()
    print(f"joe-link-linux {VERSION} on :{PORT} (tailnet + loopback only)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
