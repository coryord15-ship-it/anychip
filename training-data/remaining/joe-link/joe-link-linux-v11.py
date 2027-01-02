#!/usr/bin/env python3
"""Joe Link agent for Linux — v1.1 (kill switch + stall watchdog).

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

VERSION = "1.1-linux"
PORT = 8799
HOME_JOE = os.path.expanduser("~/joe-link")
JOBS_DIR = os.path.join(HOME_JOE, "jobs")
QUEUE_JSON = os.path.join(HOME_JOE, "queue.json")
VENV_PY = os.path.expanduser("~/gpu-venv/bin/python")
JOB_CAP_S = 7200
STALL_S = 600

ALLOWED_NETS = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("127.0.0.0/8")]

_lock = threading.Lock()
_current = {"job_id": None, "started": None, "proc": None, "kill_reason": None}
_history = []  # finished jobs, newest first, max 8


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
        m = re.match(r"PROGRESS label=(\S+) done=(\d+) total=(\d+) value=(.*)", line.strip())
        if m:
            bars[m.group(1)] = {"label": m.group(1), "done": int(m.group(2)),
                                "total": int(m.group(3)), "value": m.group(4)[:120]}
    return list(bars.values())[:40]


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
                rc = p.wait(timeout=JOB_CAP_S)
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
                out.write(f"\n[agent] killed at {JOB_CAP_S}s cap\n")
        except Exception as e:
            state = "failed"
            out.write(f"\n[agent] launch error: {e}\n")
    with _lock:
        _current["job_id"] = None
        _current["started"] = None
        _current["proc"] = None
        _current["kill_reason"] = None
        _history.insert(0, {"job_id": job_id, "state": state, "finished": datetime.now().isoformat()})
        del _history[8:]


WATCH_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joe Link (Linux)</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;font-size:20px;margin:16px}
.bar{background:#333;border-radius:8px;margin:6px 0}.fill{background:#4caf50;height:26px;border-radius:8px}
.small{font-size:15px;color:#aaa}button{background:#a33;color:rgb(255,255,255);border:0;border-radius:8px;
font-size:18px;padding:8px 18px;margin:8px 0}</style></head><body>
<h2>Joe Link — Linux</h2><div id="cur">loading…</div>
<button id="kill" style="display:none">KILL CURRENT JOB</button>
<div id="bars"></div>
<h3>QUEUE</h3><div id="q"></div><h3>FINISHED</h3><div id="h"></div>
<script>
async function tick(){let d=await (await fetch('/watch-data')).json();
document.getElementById('cur').textContent = d.current_job ? ('RUNNING: '+d.current_job) : 'ALL GOOD - idle';
document.getElementById('kill').style.display = d.current_job ? 'block' : 'none';
document.getElementById('bars').innerHTML = d.bars.map(b=>'<div>'+b.label+' — '+b.value+
 '<div class="bar"><div class="fill" style="width:'+(100*b.done/Math.max(1,b.total))+'%"></div></div></div>').join('');
document.getElementById('q').innerHTML = d.queue.items.map(i=>'<div>'+i.status.toUpperCase()+' — '+i.name+' <span class="small">'+i.note+'</span></div>').join('');
document.getElementById('h').innerHTML = d.history.map(h=>'<div>'+h.job_id+' — '+h.state+'</div>').join('');}
document.getElementById('kill').onclick = async ()=>{ if(confirm('Kill the running job?')){ await fetch('/cancel',{method:'POST'}); tick(); } };
tick(); setInterval(tick, 2000);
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
            return self._json({"version": VERSION, "current_job": _current["job_id"],
                               "gpu": _gpu_info()})
        if path == "/watch":
            body = WATCH_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if path == "/watch-data":
            bars = []
            if _current["job_id"]:
                try:
                    with open(os.path.join(JOBS_DIR, _current["job_id"], "output.txt")) as f:
                        bars = _progress_bars(f.read())
                except Exception:
                    bars = []
            return self._json({"current_job": _current["job_id"], "bars": bars,
                               "queue": _load_queue(), "history": _history})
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
        threading.Thread(target=_run_job, args=(job_id, job_dir), daemon=True).start()
        return self._json({"job_id": job_id, "state": "running"})


if __name__ == "__main__":
    os.makedirs(JOBS_DIR, exist_ok=True)
    print(f"joe-link-linux {VERSION} on :{PORT} (tailnet + loopback only)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
