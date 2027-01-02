# joe-link.py — Joe Link agent: a clean control channel between Joe
# (on his VM) and Cory's PC, replacing Dropbox file-polling.
#
# Why this exists (Nov 28, 2026): the Dropbox bench resurrected an
# interrupted job after a reboot and nearly re-ran the model load
# that had just locked the PC. Joe had no acknowledgement, no live
# status, and no kill switch — only files and sync lag. Cory ordered
# a better system. This is it.
#
# Design laws baked in:
#   - An interrupted job is DEAD. On startup, any job left queued or
#     running by a previous agent run is marked dead and NEVER runs
#     again. Rerunning takes an explicit new submission.
#   - One job at a time. A job is a single Python file, run with the
#     same interpreter that runs this agent.
#   - No key, no token, on any route (v1.4, below). The gate is
#     the source address: only Tailscale-range (100.64.0.0/10)
#     and loopback sources are accepted, on every route, checked
#     first thing. Tailscale membership is the authentication.
#   - Kill actually kills: the job's whole process tree.
#   - No autostart. Cory starts this by double-clicking the .bat.
#
# v1.2 (Nov 29, 2026): adds a read-only status dashboard for
# Cory's phone — GET /dashboard (big-text HTML page) and
# GET /dashboard-data (JSON it polls). Same source-IP law as
# everything else; these two routes additionally accept the
# token as a ?token= query parameter so a phone bookmark
# works. Nothing about job execution changed.
#
# v1.3 (Nov 29, 2026): the two dashboard routes no longer check
# the token at all (Cory's call — it's his dashboard on his own
# tailnet). The source-IP law still applies to them and runs
# first; they stay read-only. Every other route keeps token
# auth exactly as before.
#
# v1.4 (Nov 29, 2026): the token is retired everywhere, on
# Cory's ruling — "Tailscale is the key." No route checks a
# token; a token a client still sends is ignored entirely.
# The source-IP law is now the sole gate and runs first on
# every route. token.txt is still generated on first run for
# compatibility; nothing reads it back as a check.
#
# v1.5 (Dec 9, 2026): adds a live watch page — GET /watch
# (big-text HTML) and GET /watch-data (JSON it polls every
# 2 s). Same source-IP law, read-only like the dashboard.
# Where the dashboard is a status board (10 s refresh, last
# 15 output lines), the watch page is a progress view: it
# streams up to the last 60 output lines of the running job
# (or the most recent job when nothing is running) and draws
# progress bars from lines the job prints in this form:
#   PROGRESS label=<name> done=<n> total=<n> value=<text>
# Fields are space-separated key=value pairs; label, done
# and total are the ones that matter, value is free text
# shown at the right of the bar (e.g. value=4.21TF). The
# latest line for a label wins. Jobs that never print a
# PROGRESS line simply stream — no bar is faked.
#
# v1.6 (Dec 9, 2026): the watch page keeps finished work
# visible (Cory's ask — "keep finished progress somewhere
# so I can see all the stuff that's finished"). /watch-data
# gains a "history" list: the most recent finished jobs
# (done/failed/killed/dead, newest first, up to 8, the
# featured job excluded), each with its final PROGRESS bars
# and its last output line. The page renders them under a
# FINISHED heading below the live view. Read-only, same
# source-IP law, same never-500 discipline.
#
# v1.7 (Dec 9, 2026): the watch page gains a QUEUE section
# between the live view and FINISHED (Cory's ask — "is there
# a queue I can see of stuff you have lined up and where in
# line it is"). /watch-data gains a "queue" object read from
# queue.json beside the agent: a plain file Joe rewrites as
# the work list changes, one entry per lined-up item (name,
# status, note). The agent only reads it, and validates
# every field on the way in — a missing or malformed file
# degrades to an empty queue and the page shows "Queue
# unavailable". Read-only, same source-IP law, same
# never-500 discipline.
#
# v1.9 (Dec 9, 2026): the watch page goes to a panel vote.
# Cory ruled the v1.7 watch page "shit" and had four UI AIs
# redesign it; three designs are built in here so he can
# compare them live and pick the keeper:
#   - main port, /watch (and /): the Gemini design — verdict
#     hero card, truth-verdict parser, plain-language summary
#     (this folds in the v1.8 rebuild that never shipped
#     alone);
#   - PORT+1, / and /watch: the v0 design — giant verdict
#     band, urgency-sorted queue, NO SIGNAL strip;
#   - PORT+2, / and /watch: the Lovable design, recreated
#     as a single file — NOW card, UP NEXT, JUST FINISHED.
# All three poll the same /watch-data JSON (served on all
# three ports) and share one truth-verdict rule: the
# verdict comes from the job's own output, never the
# wrapper's exit alone. The two extra listeners are
# read-only (page + /watch-data; everything else 404s).
# Job execution, submit, status and the dashboard on the
# main port are unchanged.
#
# v2.0 (Dec 9, 2026): the vote is over. Cory picked the
# Gemini design on the main port ("8799/watch is fine"), so
# the v0 (PORT+1) and Lovable (PORT+2) comparison listeners
# and their page payloads are removed. One listener again:
# the main port serves the Gemini page at / and /watch plus
# every endpoint exactly as v1.9 did. /status's file record
# (joe-link-status.json) reports watch_ports as [PORT] only.
#
# Stdlib only. Runs on Windows (Cory's PC) and Linux (Joe's tests).

import json
import math
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "2.0"

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(HERE, "jobs")
TOKEN_FILE = os.path.join(HERE, "token.txt")
STATUS_FILE = os.path.join(HERE, "joe-link-status.json")
PORT = int(os.environ.get("JOE_LINK_PORT", "8799"))
BIND = os.environ.get("JOE_LINK_BIND", "0.0.0.0")
IS_WIN = platform.system() == "Windows"
MAX_TIMEOUT_S = 7200
DEFAULT_TIMEOUT_S = 1800

os.makedirs(JOBS_DIR, exist_ok=True)


def atomic_write_json(path, obj):
    """Write JSON via tmp + os.replace, with retries. The agent's
    folder lives in Dropbox on Cory's PC: the sync client briefly
    holds files open, and a bare os.replace then fails with
    WinError 5 (proven live, Nov 28 2026). Locks are transient —
    retry, then fall back to a direct write. Never raises."""
    tmp = path + ".tmp"
    for attempt in range(6):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=1)
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.15 * (attempt + 1))
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)
        return True
    except OSError:
        return False


def job_interpreter():
    """Interpreter jobs run under. Default: the agent's own Python.
    If job-python.txt sits beside the agent holding a path, jobs
    run under that interpreter instead — Cory's PC has a system
    Python (no torch) and a venv Python (torch/ROCm); GPU jobs
    need the venv."""
    cfg = os.path.join(HERE, "job-python.txt")
    try:
        with open(cfg, encoding="utf-8", errors="replace") as f:
            path = f.read().strip()
        if path and os.path.isfile(path):
            return path
    except OSError:
        pass
    return sys.executable


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_token():
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE) as f:
            tok = f.read().strip()
        if tok:
            return tok
    tok = secrets.token_urlsafe(24)
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(tok + "\n")
    return tok


TOKEN = None  # loaded in main() for compatibility only (v1.4):
# token.txt is still generated beside the script on first run,
# but no route checks it — Tailscale membership is the
# authentication now.


def allowed_source(ip):
    if ip == "127.0.0.1" or ip == "::1":
        return True
    parts = ip.split(".")
    if len(parts) == 4 and parts[0] == "100":
        try:
            return 64 <= int(parts[1]) <= 127
        except ValueError:
            return False
    return False


# ---------------- job store ----------------

class Job:
    def __init__(self, jid, name, timeout_s, gpu):
        self.id = jid
        self.name = name
        self.timeout_s = timeout_s
        self.gpu = gpu
        self.state = "queued"  # queued|running|done|failed|killed|dead
        self.exit_code = None
        self.submitted_at = now()
        self.started_at = None
        self.ended_at = None
        self.proc = None
        self.pid = None
        self.kill_requested = False
        self.kill_reason = None  # "user" | "timeout"

    def dir(self):
        return os.path.join(JOBS_DIR, self.id)

    def code_path(self):
        return os.path.join(self.dir(), "job.py")

    def out_path(self):
        return os.path.join(self.dir(), "output.txt")

    def meta_path(self):
        return os.path.join(self.dir(), "meta.json")

    def save_meta(self):
        meta = {"id": self.id, "name": self.name,
                "timeout_s": self.timeout_s, "gpu": self.gpu,
                "pid": self.pid,
                "kill_reason": self.kill_reason,
                "state": self.state, "exit_code": self.exit_code,
                "submitted_at": self.submitted_at,
                "started_at": self.started_at,
                "ended_at": self.ended_at}
        # Never raises: a state file that cannot be written this
        # instant must not brand a healthy job as failed.
        atomic_write_json(self.meta_path(), meta)

    def tail(self, max_bytes=20000):
        try:
            size = os.path.getsize(self.out_path())
            with open(self.out_path(), "rb") as f:
                if size > max_bytes:
                    f.seek(size - max_bytes)
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""


JOBS = {}
JOBS_LOCK = threading.Lock()
CURRENT = {"job": None}


def mark_dead_leftovers():
    """Startup law: nothing from a previous run ever executes."""
    for entry in sorted(os.listdir(JOBS_DIR)):
        d = os.path.join(JOBS_DIR, entry)
        mp = os.path.join(d, "meta.json")
        if not os.path.isdir(d) or not os.path.exists(mp):
            continue
        try:
            with open(mp) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        if meta.get("state") in ("queued", "running"):
            meta["state"] = "dead"
            meta["ended_at"] = now()
            atomic_write_json(mp, meta)
            print(f"[{now()}] leftover job {entry} marked DEAD "
                  f"(never auto-reruns)", flush=True)


def load_history():
    """Load past jobs from disk so status works for any job ever
    submitted. Leftovers were already marked dead above; nothing
    loaded here can run — the worker only picks up jobs whose state
    is 'queued' AND that were submitted to this live agent, which
    load order guarantees: history loads before any submission."""
    for entry in sorted(os.listdir(JOBS_DIR)):
        d = os.path.join(JOBS_DIR, entry)
        mp = os.path.join(d, "meta.json")
        if not os.path.isdir(d) or not os.path.exists(mp):
            continue
        try:
            with open(mp) as f:
                meta = json.load(f)
            job = Job(meta["id"], meta.get("name", "job"),
                      meta.get("timeout_s", DEFAULT_TIMEOUT_S),
                      meta.get("gpu", False))
            job.state = meta.get("state", "dead")
            if job.state == "queued":
                # A "queued" state read from DISK is always a
                # leftover: live submissions create queued jobs in
                # memory only, after startup. Even if the
                # dead-marking write itself failed, a disk-loaded
                # job can never become claimable.
                job.state = "dead"
            job.pid = meta.get("pid")
            job.kill_reason = meta.get("kill_reason")
            job.exit_code = meta.get("exit_code")
            job.submitted_at = meta.get("submitted_at")
            job.started_at = meta.get("started_at")
            job.ended_at = meta.get("ended_at")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        JOBS[job.id] = job


def pid_cmdline(pid):
    """Command line of a live pid, or None. Used to prove a recorded
    pid is really our orphaned job before killing anything — pids
    get reused, so identity is verified, never assumed."""
    if not pid:
        return None
    try:
        if IS_WIN:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 f"(Get-CimInstance Win32_Process -Filter "
                 f"\"ProcessId={int(pid)}\").CommandLine"],
                capture_output=True, text=True, timeout=20)
            return r.stdout.strip() or None
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            return f.read().decode("utf-8", "replace").replace(
                "\x00", " ")
    except Exception:
        return None


def sweep_orphans():
    """If the agent died but a job process survived (agent-only
    crash), the orphan is still holding whatever the job held.
    Kill verified orphans of dead jobs at startup."""
    for job in list(JOBS.values()):
        if job.state != "dead" or not job.pid:
            continue
        cmd = pid_cmdline(job.pid)
        if cmd and job.code_path() in cmd.replace("\\", "/").replace(
                "/", os.sep):
            print(f"[{now()}] orphan of {job.id} still alive "
                  f"(pid {job.pid}) -- killing", flush=True)
            if IS_WIN:
                subprocess.run(["taskkill", "/T", "/F", "/PID",
                                str(job.pid)],
                               capture_output=True, timeout=15)
            else:
                try:
                    os.killpg(os.getpgid(job.pid), signal.SIGKILL)
                except Exception as e:
                    print(f"[{now()}] orphan kill error: {e}",
                          flush=True)


def kill_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(proc.pid)],
                           capture_output=True, timeout=15)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception as e:
        print(f"[{now()}] kill_tree error: {e}", flush=True)
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def worker_loop():
    while True:
        job = None
        with JOBS_LOCK:
            for j in JOBS.values():
                if j.state == "queued":
                    # Claim atomically: the state flips to running
                    # while the lock is held, so a kill or clear
                    # can never land on a job that is secretly
                    # already picked up.
                    j.state = "running"
                    job = j
                    break
        if job is None:
            time.sleep(0.5)
            continue
        try:
            run_job(job)
        except Exception as e:
            # The worker thread must never die silently and wedge
            # the queue: land the job as failed and keep going.
            print(f"[{now()}] run_job error on {job.id}: {e}",
                  flush=True)
            try:
                job.state = "failed"
                job.ended_at = now()
                job.save_meta()
            except Exception:
                pass
            CURRENT["job"] = None


def run_job(job):
    job.started_at = now()
    job.save_meta()
    CURRENT["job"] = job.id
    print(f"[{now()}] RUNNING {job.id} ({job.name})", flush=True)
    if job.kill_requested:
        job.state = "killed"
        job.ended_at = now()
        job.save_meta()
        CURRENT["job"] = None
        print(f"[{now()}] {job.id} -> killed (before launch)",
              flush=True)
        return
    out = open(job.out_path(), "ab", buffering=0)
    kwargs = {}
    if IS_WIN:
        kwargs["creationflags"] = 0x00000200  # NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        job.proc = subprocess.Popen(
            [job_interpreter(), "-u", job.code_path()],
            stdout=out, stderr=subprocess.STDOUT,
            cwd=job.dir(), **kwargs)
    except Exception as e:
        out.write(f"LAUNCH FAILED: {e}\n".encode())
        out.close()
        job.state = "killed" if job.kill_requested else "failed"
        job.ended_at = now()
        job.save_meta()
        CURRENT["job"] = None
        return
    # Past launch: record the pid (the orphan sweep needs it) and
    # honor a kill that landed during launch. save_meta cannot
    # raise, so neither step can brand a healthy job as failed.
    job.pid = job.proc.pid
    job.save_meta()
    if job.kill_requested:
        kill_tree(job.proc)
    try:
        job.exit_code = job.proc.wait(timeout=job.timeout_s)
        if job.kill_requested:
            job.state = "killed"
        else:
            job.state = "done" if job.exit_code == 0 else "failed"
    except subprocess.TimeoutExpired:
        out.write(f"\nTIMEOUT after {job.timeout_s}s -- killed\n"
                  .encode())
        job.kill_reason = "timeout"
        kill_tree(job.proc)
        job.exit_code = None
        job.state = "killed"
    out.close()
    job.ended_at = now()
    job.save_meta()
    CURRENT["job"] = None
    print(f"[{now()}] {job.id} -> {job.state} "
          f"(exit {job.exit_code})", flush=True)


# ---------------- machine snapshot ----------------

def ram_info():
    if IS_WIN:
        import ctypes

        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual",
                         ctypes.c_ulonglong)]
        mem = MEM()
        mem.dwLength = ctypes.sizeof(MEM)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(mem)):
            return {"total_gb": round(mem.ullTotalPhys / 2**30, 1),
                    "avail_gb": round(mem.ullAvailPhys / 2**30, 1),
                    "load_pct": mem.dwMemoryLoad}
        return {}
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("MemTotal", "MemAvailable"):
                    info[k] = int(rest.split()[0]) / 2**20
        return {"total_gb": round(info.get("MemTotal", 0), 1),
                "avail_gb": round(info.get("MemAvailable", 0), 1)}
    except OSError:
        return {}


def lm_models():
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:1298/api/v0/models",
                timeout=5) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        return {m.get("modelKey") or m.get("id"): m.get("state")
                for m in d.get("data", [])}
    except Exception as e:
        return {"_error": f"{type(e).__name__}"}


def gpu_info():
    """GPU adapter memory (all adapters summed), via the same
    Get-Counter approach the job scripts use. Windows only;
    returns {} anywhere else or on any failure — the dashboard
    shows n/a rather than breaking."""
    if not IS_WIN:
        return {}
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:F0} {1:F0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=12)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return {"dedicated_mb": float(parts[0]),
                    "shared_mb": float(parts[1])}
    except Exception:
        pass
    return {}


def disk_info():
    drives = ["C:\\", "D:\\"] if IS_WIN else ["/"]
    out = {}
    for d in drives:
        try:
            u = shutil.disk_usage(d)
            key = d[0] if IS_WIN else d
            out[key] = {"free_gb": round(u.free / 2**30, 1),
                        "total_gb": round(u.total / 2**30, 1)}
        except OSError:
            pass
    return out


def elapsed_since(ts):
    try:
        t = time.strptime(ts, "%Y-%m-%d %H:%M:%S")
        return max(0, int(time.time() - time.mktime(t)))
    except (TypeError, ValueError):
        return None


def _safe(fn, fallback):
    """A vital that raises anyway degrades to its fallback —
    the never-500 rule for the dashboard is structural, not
    dependent on each helper remembering to catch."""
    try:
        return fn()
    except Exception:
        return fallback


def dashboard_data():
    """Everything the phone dashboard renders, in one JSON
    object. Any piece that fails comes back empty/null — the
    page must never 500 because a vital was unavailable."""
    with JOBS_LOCK:
        jobs = list(JOBS.values())
        cur_id = CURRENT["job"]
    current = None
    for j in jobs:
        if j.id == cur_id and j.state == "running":
            current = {
                "id": j.id, "name": j.name,
                "started_at": j.started_at,
                "elapsed_s": elapsed_since(j.started_at),
                "output_lines": j.tail(6000).splitlines()[-15:]}
            break
    queue = [{"id": j.id, "name": j.name}
             for j in jobs if j.state == "queued"]
    recent = sorted(
        jobs,
        key=lambda j: (j.submitted_at or "", j.id),
        reverse=True)[:10]
    lm = _safe(lm_models, {"_error": "unavailable"})
    return {
        "agent": "joe-link", "version": VERSION, "time": now(),
        "current": current, "queue": queue,
        "recent": [{"id": j.id, "name": j.name, "state": j.state,
                    "submitted_at": j.submitted_at,
                    "started_at": j.started_at,
                    "ended_at": j.ended_at,
                    "exit_code": j.exit_code} for j in recent],
        "ram": _safe(ram_info, {}),
        "gpu": _safe(gpu_info, {}),
        "disks": _safe(disk_info, {}),
        "lm": {"reachable": "_error" not in lm,
               "loaded": sorted(k for k, v in lm.items()
                                if k and v == "loaded")}}


PROGRESS_RE = re.compile(r"PROGRESS\s+(.*)$")
PROGRESS_KV_RE = re.compile(r"(\w+)=([^\s]+)")


def parse_progress(lines):
    """Progress bars from a job's output lines. A job opts in
    by printing lines of the form:
      PROGRESS label=<name> done=<n> total=<n> value=<text>
    The latest line per label wins; order is first-seen order.
    Anything malformed is skipped — a progress line can never
    break the watch page, and no bar is ever invented for a
    job that did not report one."""
    bars = {}
    order = []
    for line in lines:
        m = PROGRESS_RE.search(line)
        if not m:
            continue
        kv = dict(PROGRESS_KV_RE.findall(m.group(1)))
        label = kv.get("label") or "progress"
        try:
            done = float(kv["done"])
            total = float(kv["total"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(done) and math.isfinite(total)):
            # float() accepts nan/inf/1e999; those would poison
            # the JSON (bare NaN/Infinity tokens a browser's
            # strict parser rejects) — skip the line instead.
            continue
        if total <= 0:
            continue
        if label not in bars:
            order.append(label)
        bars[label] = {
            "label": label, "done": done, "total": total,
            "pct": max(0.0, min(100.0, done / total * 100.0)),
            "value": kv.get("value", "")}
    return [bars[label] for label in order[:40]]


def build_history(jobs, exclude_id):
    """Finished jobs for the watch page's FINISHED section:
    newest first, up to 8, the featured job excluded. Each
    entry carries its final PROGRESS bars (parsed from its
    output tail) and its last non-empty output line, so
    finished progress stays visible after a run ends."""
    done_states = ("done", "failed", "killed", "dead")
    finished = [j for j in jobs
                if j.state in done_states
                and j.id != exclude_id]
    finished.sort(key=lambda j: (j.submitted_at or "", j.id),
                  reverse=True)
    out = []
    for j in finished[:8]:
        lines = j.tail(30000).splitlines()
        last = ""
        for line in reversed(lines):
            if line.strip():
                last = line.strip()[:140]
                break
        out.append({
            "id": j.id, "name": j.name, "state": j.state,
            "exit_code": j.exit_code,
            "ended_at": j.ended_at,
            "progress": parse_progress(lines[-80:]),
            "last_line": last})
    return out


QUEUE_FILE = os.path.join(HERE, "queue.json")
QUEUE_STATUSES = ("done", "running", "building", "review",
                  "blocked", "queued")


def load_queue():
    """The lined-up work for the watch page's QUEUE section,
    read from queue.json beside the agent. Joe maintains the
    file from his side; the agent only reads. Shape:
      {"updated": "<text>", "items": [{"name": str,
        "status": done|running|building|review|blocked|
                  queued,
        "note": str}]}
    Every field is validated on the way in — an item with a
    non-string name or an unknown status is dropped, a
    non-string note degrades to "", the list is capped at
    40 items and each note at 200 chars. A missing or
    malformed file yields an empty queue. Never raises."""
    try:
        with open(QUEUE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {"updated": "", "items": []}
    if not isinstance(raw, dict):
        return {"updated": "", "items": []}
    updated = raw.get("updated")
    if not isinstance(updated, str):
        updated = ""
    items = []
    raw_items = raw.get("items")
    if isinstance(raw_items, list):
        for it in raw_items:
            if len(items) >= 40:
                break
            if not isinstance(it, dict):
                continue
            name = it.get("name")
            status = it.get("status")
            note = it.get("note")
            if not isinstance(name, str) or not name:
                continue
            if status not in QUEUE_STATUSES:
                continue
            if not isinstance(note, str):
                note = ""
            items.append({"name": name, "status": status,
                          "note": note[:200]})
    return {"updated": updated, "items": items}


def watch_data():
    """Everything the watch page renders: the running job if
    there is one, else the most recently submitted job, with
    a deep output tail and any PROGRESS bars it reported —
    plus the FINISHED history (v1.6) and the work queue
    (v1.7). Same never-500 rule as dashboard_data: pieces
    degrade, the page does not."""
    with JOBS_LOCK:
        jobs = list(JOBS.values())
        cur_id = CURRENT["job"]
    job = None
    live = False
    for j in jobs:
        if j.id == cur_id and j.state == "running":
            job, live = j, True
            break
    if job is None and jobs:
        job = sorted(
            jobs,
            key=lambda j: (j.submitted_at or "", j.id),
            reverse=True)[0]
    history = _safe(
        lambda: build_history(jobs, job.id if job else None),
        [])
    queue = _safe(load_queue, {"updated": "", "items": []})
    if job is None:
        return {"agent": "joe-link", "version": VERSION,
                "time": now(), "live": False, "job": None,
                "progress": [], "output_lines": [],
                "history": history, "queue": queue}
    lines = job.tail(60000).splitlines()
    return {
        "agent": "joe-link", "version": VERSION, "time": now(),
        "live": live,
        "job": {"id": job.id, "name": job.name,
                "state": job.state,
                "exit_code": job.exit_code,
                "submitted_at": job.submitted_at,
                "started_at": job.started_at,
                "ended_at": job.ended_at,
                "elapsed_s": elapsed_since(job.started_at)
                if live else None},
        "progress": _safe(lambda: parse_progress(lines), []),
        "output_lines": lines[-60:],
        "history": history, "queue": queue}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joe Link - PC Status</title>
<style>
  body { background:#101418; color:#f2f5f7; margin:0; padding:16px;
         font-family: system-ui, sans-serif; font-size:20px; }
  h1 { font-size:30px; margin:0 0 4px 0; }
  h2 { font-size:24px; margin:26px 0 8px 0; color:#9ecbff; }
  .dim { color:#9aa7b1; font-size:17px; }
  #err { display:none; background:#5a1d1d; color:#ffb4ae;
         padding:10px 12px; border-radius:8px; margin:10px 0; }
  .jobname { font-size:32px; font-weight:700; line-height:1.2; }
  .elapsed { font-size:30px; font-weight:700; color:#58a6ff; }
  pre { background:#0b0e11; border:1px solid #2b333b;
        border-radius:8px; padding:10px; font-size:18px;
        white-space:pre-wrap; word-break:break-word;
        max-height:46vh; overflow:auto; }
  .row { padding:9px 0; border-bottom:1px solid #2b333b; }
  .badge { font-weight:700; text-transform:uppercase;
           font-size:16px; padding:2px 8px; border-radius:6px;
           background:#2b333b; }
  .st-done { color:#3fb950; } .st-failed { color:#f85149; }
  .st-killed { color:#d29922; } .st-dead { color:#8b949e; }
  .st-running { color:#58a6ff; } .st-queued { color:#bc8cff; }
  .vitals { display:grid; grid-template-columns:1fr 1fr;
            gap:10px; }
  .vital { background:#171c22; border:1px solid #2b333b;
           border-radius:8px; padding:10px 12px; }
  .vital .k { color:#9aa7b1; font-size:16px; }
  .vital .v { font-size:24px; font-weight:700; }
</style>
</head>
<body>
<h1>JOE LINK &mdash; PC STATUS</h1>
<div class="dim">Updated <span id="updated">...</span></div>
<div id="err"></div>

<h2>NOW RUNNING</h2>
<div id="current"><div class="dim">Loading...</div></div>

<div id="queuewrap" style="display:none">
  <h2>QUEUED</h2>
  <div id="queue"></div>
</div>

<h2>VITALS</h2>
<div class="vitals" id="vitals"></div>

<h2>RECENT JOBS</h2>
<div id="recent"></div>

<script>
const tok = new URLSearchParams(location.search).get('token') || '';
let elapsedBase = null, elapsedAt = 0;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function fmtElapsed(s) {
  if (s === null || s === undefined) return '';
  s = Math.floor(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60),
        ss = s % 60;
  const mm = (h > 0 && m < 10) ? '0' + m : '' + m;
  const sss = ss < 10 ? '0' + ss : '' + ss;
  return (h > 0 ? h + ':' : '') + mm + ':' + sss;
}
function render(d) {
  document.getElementById('updated').textContent = d.time || '';
  const cur = document.getElementById('current');
  cur.textContent = '';
  elapsedBase = null;
  if (d.current) {
    cur.appendChild(el('div', 'jobname', d.current.name));
    const meta = el('div');
    meta.appendChild(document.createTextNode('Running for '));
    const es = el('span', 'elapsed', fmtElapsed(d.current.elapsed_s));
    es.id = 'elapsed';
    meta.appendChild(es);
    meta.appendChild(document.createTextNode(
      '  (started ' + (d.current.started_at || '') + ')'));
    cur.appendChild(meta);
    const pre = el('pre', null,
      (d.current.output_lines || []).join('\\n'));
    cur.appendChild(pre);
    if (typeof d.current.elapsed_s === 'number') {
      elapsedBase = d.current.elapsed_s;
      elapsedAt = Date.now();
    }
  } else {
    cur.appendChild(el('div', 'jobname', 'Nothing running'));
  }
  const qw = document.getElementById('queuewrap');
  const q = document.getElementById('queue');
  q.textContent = '';
  if (d.queue && d.queue.length) {
    qw.style.display = '';
    d.queue.forEach(j => q.appendChild(
      el('div', 'row', j.name)));
  } else {
    qw.style.display = 'none';
  }
  const v = document.getElementById('vitals');
  v.textContent = '';
  function vital(k, val) {
    const box = el('div', 'vital');
    box.appendChild(el('div', 'k', k));
    box.appendChild(el('div', 'v', val));
    v.appendChild(box);
  }
  const ram = d.ram || {};
  vital('RAM free', ('avail_gb' in ram)
    ? ram.avail_gb + ' GB of ' + ram.total_gb : 'n/a');
  const gpu = d.gpu || {};
  vital('GPU dedicated', ('dedicated_mb' in gpu)
    ? Math.round(gpu.dedicated_mb) + ' MB' : 'n/a');
  vital('GPU shared', ('shared_mb' in gpu)
    ? Math.round(gpu.shared_mb) + ' MB' : 'n/a');
  const lm = d.lm || {};
  vital('LM Studio', !lm.reachable ? 'not reachable'
    : (lm.loaded && lm.loaded.length ? lm.loaded.join(', ')
                                      : 'no model loaded'));
  const disks = d.disks || {};
  ['C', 'D'].forEach(k => {
    vital(k + ': free', disks[k]
      ? disks[k].free_gb + ' GB of ' + disks[k].total_gb : 'n/a');
  });
  const rec = document.getElementById('recent');
  rec.textContent = '';
  (d.recent || []).forEach(j => {
    const row = el('div', 'row');
    const b = el('span', 'badge st-' + j.state, j.state);
    row.appendChild(b);
    row.appendChild(document.createTextNode(' ' + j.name));
    const when = j.ended_at || j.started_at || j.submitted_at || '';
    if (when) row.appendChild(el('div', 'dim', when));
    rec.appendChild(row);
  });
}
async function load() {
  const err = document.getElementById('err');
  try {
    const r = await fetch('/dashboard-data',
      {headers: {'X-Joe-Token': tok}});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    render(await r.json());
    err.style.display = 'none';
  } catch (e) {
    err.style.display = 'block';
    err.textContent = 'Update failed (' + e.message + ') - retrying';
  }
}
setInterval(() => {
  if (elapsedBase !== null) {
    const e = document.getElementById('elapsed');
    if (e) e.textContent = fmtElapsed(
      elapsedBase + (Date.now() - elapsedAt) / 1000);
  }
}, 1000);
load();
setInterval(load, 10000);
</script>
</body>
</html>
"""


WATCH_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>JOE LINK — LIVE WATCH</title>
  <style>
    :root {
      --bg: #07090d;
      --surface: #10141d;
      --surface-elevated: #171d2b;
      --border: #263045;
      --text-primary: #f8fafc;
      --text-secondary: #cbd5e1;
      --text-muted: #94a3b8;

      /* High-contrast distance-readable status palette */
      --status-running: #38bdf8;
      --status-running-bg: rgba(56, 189, 248, 0.14);
      --status-built: #22c55e;
      --status-built-bg: rgba(34, 197, 94, 0.16);
      --status-failed: #ef4444;
      --status-failed-bg: rgba(239, 68, 68, 0.18);
      --status-notbuilt: #f59e0b;
      --status-notbuilt-bg: rgba(245, 158, 11, 0.16);
      --status-idle: #94a3b8;
      --status-idle-bg: rgba(148, 163, 184, 0.12);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      background-color: var(--bg);
      color: var(--text-primary);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.35;
      padding: clamp(14px, 3vw, 28px);
      max-width: 1280px;
      margin: 0 auto;
      -webkit-font-smoothing: antialiased;
    }

    /* TOP BAR */
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 20px;
      padding-bottom: 14px;
      border-bottom: 2px solid var(--border);
    }

    .brand {
      font-size: clamp(1.25rem, 2.5vw, 1.75rem);
      font-weight: 900;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--text-secondary);
    }

    .conn-pill {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      background: var(--surface);
      border: 2px solid var(--border);
      padding: 8px 16px;
      border-radius: 999px;
      font-size: clamp(1rem, 2vw, 1.25rem);
      font-weight: 700;
      color: var(--text-primary);
    }

    .pulse-dot {
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--status-built);
      box-shadow: 0 0 12px var(--status-built);
      animation: pulse 2s infinite;
    }

    .conn-pill.offline .pulse-dot {
      background: var(--status-notbuilt);
      box-shadow: 0 0 12px var(--status-notbuilt);
    }

    /* v1.9 graft from the v0 design: a stale feed must never
       pass for a live one — the pill goes solid red. */
    .conn-pill.nosignal {
      background: var(--status-failed);
      border-color: var(--status-failed);
      color: #ffffff;
    }

    .conn-pill.nosignal .pulse-dot {
      background: #ffffff;
      box-shadow: none;
      animation: none;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.88); }
    }

    /* HERO VERDICT CARD (10-FOOT ANCHOR) */
    .hero-card {
      background: var(--surface);
      border: 4px solid var(--status-running);
      border-radius: 20px;
      padding: clamp(20px, 4vw, 36px);
      margin-bottom: 28px;
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55);
      transition: border-color 0.25s ease, background-color 0.25s ease;
    }

    .hero-card[data-verdict="RUNNING"] {
      border-color: var(--status-running);
      background: linear-gradient(180deg, var(--status-running-bg) 0%, var(--surface) 55%);
    }
    .hero-card[data-verdict="BUILT"] {
      border-color: var(--status-built);
      background: linear-gradient(180deg, var(--status-built-bg) 0%, var(--surface) 55%);
    }
    .hero-card[data-verdict="FAILED"] {
      border-color: var(--status-failed);
      background: linear-gradient(180deg, var(--status-failed-bg) 0%, var(--surface) 55%);
    }
    .hero-card[data-verdict="NOT BUILT"] {
      border-color: var(--status-notbuilt);
      background: linear-gradient(180deg, var(--status-notbuilt-bg) 0%, var(--surface) 55%);
    }
    .hero-card[data-verdict="IDLE"],
    .hero-card[data-verdict="QUEUED"] {
      border-color: var(--border);
    }

    .verdict-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 12px;
    }

    .verdict-badge {
      font-size: clamp(2.6rem, 7.5vw, 5.2rem);
      font-weight: 950;
      letter-spacing: 0.03em;
      line-height: 1;
      text-transform: uppercase;
    }

    [data-verdict="RUNNING"] .verdict-badge { color: var(--status-running); }
    [data-verdict="BUILT"] .verdict-badge { color: var(--status-built); }
    [data-verdict="FAILED"] .verdict-badge { color: var(--status-failed); }
    [data-verdict="NOT BUILT"] .verdict-badge { color: var(--status-notbuilt); }
    [data-verdict="IDLE"] .verdict-badge,
    [data-verdict="QUEUED"] .verdict-badge { color: var(--status-idle); }

    .elapsed-timer {
      font-size: clamp(1.5rem, 3.5vw, 2.4rem);
      font-weight: 800;
      font-variant-numeric: tabular-nums;
      color: var(--text-secondary);
      background: rgba(0, 0, 0, 0.35);
      padding: 6px 16px;
      border-radius: 12px;
      border: 1px solid var(--border);
    }

    .job-title {
      font-size: clamp(1.75rem, 4.5vw, 3rem);
      font-weight: 800;
      color: var(--text-primary);
      margin-bottom: 16px;
      word-break: break-word;
    }

    /* PLAIN-ENGLISH SUMMARY CALLOUT (REPLACES RAW CODE DUMP) */
    .summary-box {
      background: rgba(0, 0, 0, 0.42);
      border-left: 6px solid var(--text-secondary);
      border-radius: 10px;
      padding: 16px 20px;
      margin-bottom: 24px;
      font-size: clamp(1.25rem, 2.6vw, 1.65rem);
      font-weight: 600;
      color: var(--text-primary);
    }

    [data-verdict="FAILED"] .summary-box { border-left-color: var(--status-failed); }
    [data-verdict="BUILT"] .summary-box { border-left-color: var(--status-built); }
    [data-verdict="RUNNING"] .summary-box { border-left-color: var(--status-running); }
    [data-verdict="NOT BUILT"] .summary-box { border-left-color: var(--status-notbuilt); }

    /* PROGRESS BARS */
    .progress-list {
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    .progress-item {
      background: var(--surface-elevated);
      padding: 16px 20px;
      border-radius: 14px;
      border: 1px solid var(--border);
    }

    .progress-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 10px;
      font-size: clamp(1.25rem, 2.4vw, 1.6rem);
      font-weight: 800;
    }

    .progress-numbers {
      font-variant-numeric: tabular-nums;
      color: var(--status-running);
    }

    .bar-track {
      width: 100%;
      height: 26px;
      background: #06080c;
      border-radius: 999px;
      overflow: hidden;
      border: 2px solid var(--border);
    }

    .bar-track.mini {
      height: 12px;
      border-width: 1px;
    }

    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #0284c7, #38bdf8);
      border-radius: 999px;
      transition: width 0.35s ease;
    }

    .hero-card[data-verdict="FAILED"] .bar-fill {
      background: linear-gradient(90deg, #b91c1c, #ef4444);
    }

    .hero-card[data-verdict="BUILT"] .bar-fill {
      background: linear-gradient(90deg, #15803d, #22c55e);
    }

    .hist-bars {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-top: 4px;
    }

    .hist-bar-label {
      font-size: 1rem;
      font-weight: 700;
      color: var(--text-secondary);
    }

    /* LOWER GRID: QUEUE & FINISHED */
    .lower-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 28px;
    }

    @media (min-width: 900px) {
      .lower-grid {
        grid-template-columns: 1.35fr 1fr;
      }
    }

    section.panel {
      background: var(--surface);
      border: 2px solid var(--border);
      border-radius: 20px;
      padding: clamp(18px, 3vw, 26px);
    }

    .section-heading {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: clamp(1.4rem, 2.8vw, 1.9rem);
      font-weight: 900;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--text-primary);
      margin-bottom: 18px;
      padding-bottom: 12px;
      border-bottom: 2px solid var(--border);
    }

    .count-pill {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      padding: 4px 14px;
      border-radius: 999px;
      font-size: 1.15rem;
      color: var(--text-secondary);
    }

    .queue-updated {
      font-size: 1rem;
      color: var(--text-muted);
      margin: -8px 0 12px 0;
    }

    .card-stack {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .item-card {
      background: var(--surface-elevated);
      border: 2px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .item-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }

    .item-name {
      font-size: clamp(1.3rem, 2.5vw, 1.65rem);
      font-weight: 800;
      color: var(--text-primary);
      word-break: break-word;
    }

    .item-note {
      font-size: clamp(1.1rem, 2.1vw, 1.35rem);
      font-weight: 500;
      color: var(--text-secondary);
      word-break: break-word;
    }

    .tag {
      font-size: 1.05rem;
      font-weight: 900;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      padding: 6px 12px;
      border-radius: 8px;
      white-space: nowrap;
    }

    .tag-running, .tag-building { background: var(--status-running-bg); color: var(--status-running); border: 1px solid var(--status-running); }
    .tag-built, .tag-done { background: var(--status-built-bg); color: var(--status-built); border: 1px solid var(--status-built); }
    .tag-failed, .tag-blocked { background: var(--status-failed-bg); color: var(--status-failed); border: 1px solid var(--status-failed); }
    .tag-notbuilt, .tag-review { background: var(--status-notbuilt-bg); color: var(--status-notbuilt); border: 1px solid var(--status-notbuilt); }
    .tag-queued { background: var(--status-idle-bg); color: var(--text-secondary); border: 1px solid var(--border); }

    .empty-state {
      font-size: 1.3rem;
      color: var(--text-muted);
      padding: 18px 0;
      text-align: center;
      font-weight: 600;
    }
  </style>
</head>
<body>

  <header>
    <div class="brand">JOE LINK // LIVE WATCH</div>
    <div id="connPill" class="conn-pill">
      <span class="pulse-dot"></span>
      <span id="updatedText">Connecting...</span>
    </div>
  </header>

  <main>
    <!-- 1. HERO VERDICT SECTION -->
    <section id="heroCard" class="hero-card" data-verdict="RUNNING" aria-live="polite">
      <div class="verdict-row">
        <div id="heroVerdict" class="verdict-badge">LOADING</div>
        <div id="heroElapsed" class="elapsed-timer">--:--</div>
      </div>
      <h1 id="heroJobName" class="job-title">Waiting for status feed...</h1>
      <div id="heroSummary" class="summary-box">
        Checking job runner state...
      </div>
      <div id="progressContainer" class="progress-list"></div>
    </section>

    <!-- 2. QUEUE & FINISHED SECTIONS -->
    <div class="lower-grid">
      <section class="panel">
        <div class="section-heading">
          <span>Up Next / Queue</span>
          <span id="queueCount" class="count-pill">0</span>
        </div>
        <div id="queueUpdated" class="queue-updated" style="display:none"></div>
        <div id="queueList" class="card-stack"></div>
      </section>

      <section class="panel">
        <div class="section-heading">
          <span>Just Finished</span>
          <span id="finishedCount" class="count-pill">0</span>
        </div>
        <div id="finishedList" class="card-stack"></div>
      </section>
    </div>
  </main>

  <script>
    // Joe Link watch page (v1.9, Gemini design from the Dec 9 UI
    // panel, adapted to the agent's real /watch-data schema).
    const STATUS_ENDPOINT = '/watch-data';
    const POLL_INTERVAL_MS = 2000;
    const STALE_MS = 10000;

    let lastOkAt = 0;
    let everOk = false;
    let demoActive = false;
    let liveBase = null; // {sec, at} — local tick for the elapsed timer

    // === VERDICT CORE (test-extractable) ===
    // Truth-verdict resolution, calibrated against this project's
    // real job outputs (Dec 8-9, 2026). The wrapper's state alone
    // lies: build jobs exit 0 while printing "verdict: not-built".
    // Tiers, highest authority first:
    //   1. the job's closing === banner === parenthetical
    //      (verdict: ...) / (status=...)
    //   2. structured result markers ("calibrated_all_pass": true,
    //      "status": "incomplete", ...)
    //   3. guarded whole-tail scan (not-built, then failure, then
    //      success signatures; benign lines are skipped)
    //   4. agent state / exit code defaults.
    function verdictFromText(text) {
      const notBuilt = /(not[- ]built|build-ok\s*=\s*false|status\s*=\s*blocked)/i;
      const fail = /(build failed|compilation failed|fatal error|traceback|segmentation fault|out of memory|cuda error|rocm error|cmake error|error C\d{3,4}\b|\bfailed\b|\bfail\b|\bfailure\b|\bcrash(?:ed|es)?\b|exit code [1-9]|rc\s*=\s*[1-9]\d*)/i;
      const ok = /(build-ok\s*=\s*true|status\s*=\s*(done|ok)|verdict:\s*(built|pass|ok|done)|built successfully|build succeeded|compiled successfully|\bpass(?:ed)?\b)/i;
      if (notBuilt.test(text)) return 'NOT BUILT';
      if (fail.test(text)) return 'FAILED';
      if (ok.test(text)) return 'BUILT';
      return null;
    }

    const BENIGN_RE = /(\b0\s+(errors?|failures?|failed)\b|(errors?|failures?|failed)\s*[:=]\s*0\b|failures?\s*[:=]\s*\[\s*\]|\bno\s+(failure|failures|error|errors|fail)\b|performing test\b[^\n]*-\s*failed)/i;

    function resolveTruthVerdict(rawState, rawOutput, exitCode) {
      const state = String(rawState || '').toUpperCase().trim();
      if (state === 'RUNNING') return 'RUNNING';
      if (state === 'QUEUED') return 'QUEUED';
      if (state === 'FAILED' || state === 'KILLED' || state === 'DEAD' || state === 'ERROR') return 'FAILED';
      const text = String(rawOutput || '').replace(/\\n/g, '\n');
      const lines = text.split('\n');
      // Tier 1: closing === banner === (the last one wins).
      let banner = '';
      for (const l of lines) {
        if (/^\s*===.*===\s*$/.test(l)) banner = l;
      }
      if (banner) {
        // The build script's own "partial" category: the binaries
        // WERE built; only the smoke verification is missing. The
        // summary line carries the caveat, the verdict is BUILT.
        if (/verdict:\s*partial/i.test(banner)) return 'BUILT';
        const v = verdictFromText(banner);
        if (v) return v;
      }
      // Tier 2: structured result markers.
      if (/"\w*_all_pass"\s*:\s*true/i.test(text)) return 'BUILT';
      const statusMatch = text.match(/"status"\s*:\s*"(incomplete|failed|fail|blocked)/i);
      if (statusMatch) {
        return statusMatch[1].toLowerCase() === 'blocked' ? 'NOT BUILT' : 'FAILED';
      }
      if (/\bverdict:\s*.*\bincomplete\b/i.test(text)) return 'FAILED';
      if (/"status"\s*:\s*"(done|ok)"/i.test(text)) return 'BUILT';
      if (/^\s*verdict:\s*.*\bworks\b/im.test(text)) return 'BUILT';
      // Tier 3: guarded whole-tail scan.
      const kept = lines.filter(l => !BENIGN_RE.test(l)).join('\n');
      const v3 = verdictFromText(kept);
      if (v3) return v3;
      // Tier 4: defaults.
      if (typeof exitCode === 'number' && exitCode !== 0) return 'FAILED';
      if (state === 'DONE' || state === 'BUILT' || state === 'SUCCESS') return 'BUILT';
      if (state === 'BLOCKED') return 'NOT BUILT';
      return state || 'IDLE';
    }
    // === END VERDICT CORE ===

    /**
     * Strips JSON wrappers, escaped "\n" sequences, and stack-trace
     * noise to extract a clean, human-readable 1-2 line status
     * summary. (Gemini's summarizer; the priority list is extended
     * with this project's own verdict vocabulary.)
     */
    function summarizeRawOutput(rawText) {
      if (!rawText || typeof rawText !== 'string') return '';

      let cleaned = rawText
        .replace(/\\r\\n|\\n|\\r/g, '\n')
        .replace(/\\t/g, ' ')
        .replace(/\\"/g, '"')
        .replace(/[{}\[\]]/g, ' ')
        .replace(/"(stdout|stderr|output|tail|message|log)"\s*:/gi, ' ');

      const lines = cleaned
        .split('\n')
        .map(l => l.replace(/\s+/g, ' ').trim())
        .filter(l => l.length > 2 && !/^[-=.*#]+$/.test(l));

      if (lines.length === 0) return '';

      const priorityRegex = /(failed|error|exception|fatal|not[- ]built|build-ok|verdict|succeeded|built successfully|complete|finished|aborted|passed)/i;
      const signalLines = lines.filter(l => priorityRegex.test(l));

      const chosen = signalLines.length > 0
        ? signalLines.slice(-2)
        : lines.slice(-2);

      let summary = chosen.join(' — ');
      if (summary.length > 180) {
        summary = summary.slice(0, 177) + '...';
      }
      return summary;
    }

    function formatElapsed(seconds) {
      if (typeof seconds !== 'number' || isNaN(seconds) || seconds < 0) return '--:--';
      const hrs = Math.floor(seconds / 3600);
      const mins = Math.floor((seconds % 3600) / 60);
      const secs = Math.floor(seconds % 60);
      const pad = n => String(n).padStart(2, '0');
      return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
    }

    function fmtNum(n) {
      return (typeof n === 'number' && n % 1 === 0)
        ? String(Math.round(n)) : String(n);
    }

    function escapeHtml(str) {
      return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function mapTagClass(status) {
      const s = String(status || '').toLowerCase().trim();
      if (s === 'running') return 'tag-running';
      if (s === 'building') return 'tag-building';
      if (s === 'done' || s === 'built') return 'tag-built';
      if (s === 'failed' || s === 'blocked') return 'tag-failed';
      if (s === 'review' || s === 'not built') return 'tag-notbuilt';
      return 'tag-queued';
    }

    function formatQueueStatus(status) {
      const s = String(status || 'queued').toUpperCase();
      if (s === 'DONE') return 'BUILT';
      return s;
    }

    function parseTs(s) {
      if (!s) return null;
      const d = new Date(String(s).replace(' ', 'T'));
      return isNaN(d) ? null : d;
    }

    function jobElapsed(data) {
      const job = data.job;
      if (!job) return null;
      if (typeof job.elapsed_s === 'number') return job.elapsed_s;
      const a = parseTs(job.started_at);
      const b = parseTs(job.ended_at);
      if (a && b) return Math.max(0, (b - a) / 1000);
      return null;
    }

    // v0 graft: the queue sorts by urgency — what needs Cory
    // first, then what's moving, then what's waiting, then done.
    const QUEUE_RANK = { blocked: 0, review: 1, running: 2, building: 3, queued: 4, done: 5 };

    function renderDashboard(data, isDemo) {
      const job = data.job || null;
      const rawOutput = Array.isArray(data.output_lines) ? data.output_lines.join('\n') : '';
      const verdict = job
        ? resolveTruthVerdict(job.state, rawOutput, job.exit_code)
        : 'IDLE';
      const summary = summarizeRawOutput(rawOutput);

      // Update Hero Card
      const heroCard = document.getElementById('heroCard');
      heroCard.setAttribute('data-verdict', verdict);
      document.getElementById('heroVerdict').textContent = verdict;
      const elapsed = jobElapsed(data);
      liveBase = (data.live && typeof elapsed === 'number')
        ? { sec: elapsed, at: Date.now() } : null;
      document.getElementById('heroElapsed').textContent =
        typeof elapsed === 'number' ? formatElapsed(elapsed) : '--:--';
      document.getElementById('heroJobName').textContent =
        job ? (job.name || 'Unnamed job') : 'No jobs yet';

      const defaultSummaries = {
        'RUNNING': 'Job is running now.',
        'BUILT': 'Finished cleanly.',
        'FAILED': 'This job failed — the summary below says where.',
        'NOT BUILT': 'The job ran, but the build did not happen.',
        'QUEUED': 'Waiting to run.',
        'IDLE': 'Nothing has run yet.'
      };
      document.getElementById('heroSummary').textContent =
        summary || defaultSummaries[verdict] || '';

      // Update Progress Bars (real schema: data.progress, pct
      // precomputed by the agent, value is free text)
      const progressContainer = document.getElementById('progressContainer');
      const bars = Array.isArray(data.progress) ? data.progress : [];
      if (bars.length === 0) {
        progressContainer.innerHTML = '';
      } else {
        progressContainer.innerHTML = bars.map(bar => {
          const total = Number(bar.total) || 0;
          const done = Number(bar.done) || 0;
          let pct = (typeof bar.pct === 'number') ? bar.pct
            : (total > 0 ? Math.round(done / total * 100) : 0);
          pct = Math.max(0, Math.min(100, Math.round(pct)));
          const nums = bar.value
            ? `${escapeHtml(bar.value)} · ${pct}%`
            : `${fmtNum(done)} / ${fmtNum(total)} (${pct}%)`;
          return `
            <div class="progress-item">
              <div class="progress-header">
                <span>${escapeHtml(bar.label || 'Progress')}</span>
                <span class="progress-numbers">${nums}</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill" style="width: ${pct}%"></div>
              </div>
            </div>
          `;
        }).join('');
      }

      // Update Queue (real schema: data.queue.items, urgency sort)
      const queueObj = data.queue || {};
      const items = (Array.isArray(queueObj.items) ? queueObj.items : [])
        .map((it, i) => ({ it, i }))
        .sort((a, b) =>
          ((QUEUE_RANK[a.it.status] ?? 9) - (QUEUE_RANK[b.it.status] ?? 9))
          || (a.i - b.i))
        .map(x => x.it);
      document.getElementById('queueCount').textContent = items.length;
      const queueUpdated = document.getElementById('queueUpdated');
      if (queueObj.updated) {
        queueUpdated.style.display = '';
        queueUpdated.textContent = 'List updated ' + queueObj.updated;
      } else {
        queueUpdated.style.display = 'none';
      }
      const queueList = document.getElementById('queueList');
      if (items.length === 0) {
        queueList.innerHTML = `<div class="empty-state">Queue is empty</div>`;
      } else {
        queueList.innerHTML = items.map(item => {
          const label = formatQueueStatus(item.status);
          return `
            <div class="item-card">
              <div class="item-top">
                <span class="item-name">${escapeHtml(item.name)}</span>
                <span class="tag ${mapTagClass(item.status)}">${escapeHtml(label)}</span>
              </div>
              ${item.note ? `<div class="item-note">${escapeHtml(item.note)}</div>` : ''}
            </div>
          `;
        }).join('');
      }

      // Update Finished History (real schema: data.history; the
      // verdict comes from the job's own final line, never from
      // the wrapper state alone)
      const finished = Array.isArray(data.history) ? data.history : [];
      document.getElementById('finishedCount').textContent = finished.length;
      const finishedList = document.getElementById('finishedList');
      if (finished.length === 0) {
        finishedList.innerHTML = `<div class="empty-state">No finished jobs yet</div>`;
      } else {
        finishedList.innerHTML = finished.map(item => {
          const itemVerdict = resolveTruthVerdict(
            item.state, item.last_line || '', item.exit_code);
          const bars = Array.isArray(item.progress) ? item.progress : [];
          const barsHtml = bars.length ? `
            <div class="hist-bars">
              ${bars.map(bar => {
                let pct = (typeof bar.pct === 'number') ? bar.pct : 0;
                pct = Math.max(0, Math.min(100, Math.round(pct)));
                return `
                  <div>
                    <div class="hist-bar-label">${escapeHtml(bar.label || 'Progress')} · ${pct}%</div>
                    <div class="bar-track mini"><div class="bar-fill" style="width: ${pct}%"></div></div>
                  </div>`;
              }).join('')}
            </div>` : '';
          return `
            <div class="item-card">
              <div class="item-top">
                <span class="item-name">${escapeHtml(item.name)}</span>
                <span class="tag ${mapTagClass(itemVerdict)}">${escapeHtml(itemVerdict)}</span>
              </div>
              ${item.last_line ? `<div class="item-note">${escapeHtml(item.last_line)}</div>` : ''}
              ${barsHtml}
            </div>
          `;
        }).join('');
      }
    }

    // Connection pill: LIVE stamp, DEMO flag, and the v0-grafted
    // NO SIGNAL state when the feed goes stale (>10 s).
    function updateConn() {
      const pill = document.getElementById('connPill');
      const txt = document.getElementById('updatedText');
      const nowMs = Date.now();
      pill.classList.remove('offline', 'nosignal');
      if (demoActive) {
        pill.classList.add('offline');
        txt.textContent = 'DEMO DATA • no feed';
      } else if (lastOkAt && nowMs - lastOkAt > STALE_MS) {
        pill.classList.add('nosignal');
        txt.textContent = 'NO SIGNAL — last update '
          + Math.round((nowMs - lastOkAt) / 1000) + 's ago';
      } else if (lastOkAt) {
        txt.textContent = 'LIVE • ' + new Date(lastOkAt)
          .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      }
      if (liveBase) {
        const e = document.getElementById('heroElapsed');
        if (e) e.textContent = formatElapsed(
          liveBase.sec + (nowMs - liveBase.at) / 1000);
      }
    }

    // Sample payload in the REAL /watch-data schema, used only
    // when the feed has never answered (standalone preview).
    const DEMO_PAYLOAD = {
      agent: 'joe-link', version: 'demo', live: true,
      job: {
        id: 'demo', name: 'llama-cpp-build-rocm', state: 'running',
        exit_code: null, submitted_at: null, started_at: null,
        ended_at: null, elapsed_s: 754
      },
      progress: [
        { label: 'env', done: 6, total: 6, pct: 100, value: '' },
        { label: 'configure', done: 1, total: 1, pct: 100, value: '' },
        { label: 'build', done: 4, total: 6, pct: 66.7, value: 'build-ok=pending' }
      ],
      output_lines: [
        '-- HIP and hipBLAS found',
        '-- Configuring done',
        '[42/96] Building CXX object ggml-hip.cpp.o'
      ],
      history: [
        {
          id: 'd1', name: 'fused-attention', state: 'done',
          exit_code: 0, ended_at: null, progress: [],
          last_line: '=== FUSED ATTENTION DONE (status=done) ==='
        },
        {
          id: 'd2', name: 'llama-cpp-build-rocm', state: 'done',
          exit_code: 0, ended_at: null, progress: [],
          last_line: '=== LLAMA.CPP ROCM BUILD DONE (verdict: not-built: stage 2: cmake --build failed (rc=2)) ==='
        }
      ],
      queue: {
        updated: 'demo',
        items: [
          { name: 'Syophyte Scaler — Stage 2', status: 'queued', note: 'Synthetic harness first' },
          { name: 'MTP retry on our build', status: 'blocked', note: 'Waiting on the from-source build' },
          { name: 'INT8 speed pass', status: 'review', note: 'Needs a look before submit' }
        ]
      }
    };

    async function pollStatus() {
      try {
        const res = await fetch(`${STATUS_ENDPOINT}?t=${Date.now()}`, { cache: 'no-store' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = await res.json();
        everOk = true;
        demoActive = false;
        lastOkAt = Date.now();
        renderDashboard(json, false);
      } catch (err) {
        // Demo data only until the feed answers once; after that a
        // dead feed shows NO SIGNAL over the last real data.
        if (!everOk && !demoActive) {
          demoActive = true;
          renderDashboard(DEMO_PAYLOAD, true);
        }
      }
      updateConn();
    }

    pollStatus();
    setInterval(pollStatus, POLL_INTERVAL_MS);
    setInterval(updateConn, 1000);
  </script>
</body>
</html>
"""


# ---------------- HTTP ----------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_raw(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _guard_page(self):
        """Guard for the two read-only dashboard routes. Since
        v1.4 this is exactly the same guard as every other
        route — the source-IP law and nothing else — so it
        simply delegates to _guard() and the two can never
        drift apart."""
        return self._guard()

    def _guard(self):
        # v1.4: the source-IP law is the whole gate, on every
        # route, checked first. Tailscale membership is the
        # authentication. A token a client still sends (the
        # X-Joe-Token header Joe's existing client sets) is
        # ignored entirely — present, absent, or wrong makes
        # no difference.
        ip = self.client_address[0]
        if not allowed_source(ip):
            self._send(403, {"error": "source not allowed"})
            self.close_connection = True
            return False
        return True

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return {}
        n = max(0, min(n, 6_000_000))
        raw = self.rfile.read(n) if n > 0 else b""
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            return {}

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/dashboard", "/dashboard-data",
                    "/watch", "/watch-data", "/"):
            if not self._guard_page():
                return
            if path == "/watch-data":
                self._send(200, _safe(watch_data, {
                    "agent": "joe-link", "version": VERSION,
                    "time": now(), "live": False, "job": None,
                    "progress": [], "output_lines": [],
                    "history": [],
                    "queue": {"updated": "", "items": []}}))
            elif path in ("/", "/watch"):
                self._send_raw(
                    200, WATCH_HTML.encode("utf-8"),
                    "text/html; charset=utf-8")
            elif path == "/dashboard":
                self._send_raw(200, DASHBOARD_HTML.encode("utf-8"),
                                "text/html; charset=utf-8")
            else:
                self._send(200, dashboard_data())
            return
        if not self._guard():
            return
        if path == "/status":
            with JOBS_LOCK:
                queue = [j.id for j in JOBS.values()
                         if j.state == "queued"]
            self._send(200, {
                "agent": "joe-link", "version": VERSION,
                "time": now(),
                "python": sys.version.split()[0],
                "platform": platform.system(),
                "current_job": CURRENT["job"], "queue": queue,
                "ram": ram_info(), "lm_models": lm_models()})
            return
        m = re.fullmatch(r"/jobs/([\w\-]+)", path)
        if m:
            with JOBS_LOCK:
                job = JOBS.get(m.group(1))
            if job is None:
                self._send(404, {"error": "no such job"})
                return
            self._send(200, {
                "id": job.id, "name": job.name, "state": job.state,
                "kill_reason": job.kill_reason,
                "exit_code": job.exit_code,
                "submitted_at": job.submitted_at,
                "started_at": job.started_at,
                "ended_at": job.ended_at, "gpu": job.gpu,
                "output_tail": job.tail()})
            return
        self._send(404, {"error": "unknown path"})

    def do_POST(self):
        if not self._guard():
            return
        path = self.path.split("?")[0]
        if path == "/jobs":
            body = self._body()
            name = str(body.get("name") or "job")[:60]
            code = body.get("code")
            if not isinstance(code, str) or not code:
                self._send(400, {"error": "code required"})
                return
            if len(code) > 5_000_000:
                self._send(400, {"error": "code too large"})
                return
            try:
                timeout_s = int(body.get("timeout_s")
                                or DEFAULT_TIMEOUT_S)
            except (TypeError, ValueError):
                self._send(400, {"error": "bad timeout_s"})
                return
            timeout_s = max(10, min(timeout_s, MAX_TIMEOUT_S))
            slug = re.sub(r"[^a-z0-9]+", "-",
                          name.lower()).strip("-") or "job"
            jid = (time.strftime("%Y%m%d-%H%M%S") + "-" + slug)
            with JOBS_LOCK:
                base, n = jid, 2
                while jid in JOBS or os.path.exists(
                        os.path.join(JOBS_DIR, jid)):
                    jid = f"{base}-{n}"
                    n += 1
                job = Job(jid, name, timeout_s,
                          bool(body.get("gpu")))
                os.makedirs(job.dir(), exist_ok=True)
                with open(job.code_path(), "w",
                          encoding="utf-8") as f:
                    f.write(code)
                job.save_meta()
                JOBS[jid] = job
            print(f"[{now()}] QUEUED {jid} ({name})", flush=True)
            self._send(202, {"id": jid, "state": "queued"})
            return
        m = re.fullmatch(r"/jobs/([\w\-]+)/kill", path)
        if m:
            with JOBS_LOCK:
                job = JOBS.get(m.group(1))
            if job is None:
                self._send(404, {"error": "no such job"})
                return
            if job.state == "queued":
                with JOBS_LOCK:
                    if job.state == "queued":
                        job.state = "killed"
                        job.kill_reason = "user"
                        job.ended_at = now()
                        job.save_meta()
                        self._send(200, {"id": job.id,
                                         "state": "killed",
                                         "was": "queued"})
                        return
            if job.state == "running":
                # Set the flag unconditionally: even if the process
                # handle is not assigned yet, run_job checks the
                # flag before and after launch, so the kill lands.
                job.kill_requested = True
                job.kill_reason = "user"
                if job.proc is not None:
                    kill_tree(job.proc)
                if job.state != "running":
                    # It finished on its own in the race window;
                    # report what actually happened.
                    self._send(200, {"id": job.id,
                                     "state": job.state,
                                     "note": "finished before "
                                             "kill landed"})
                    return
                self._send(200, {"id": job.id, "state": "killing"})
                return
            self._send(200, {"id": job.id, "state": job.state,
                             "note": "not running"})
            return
        if path == "/queue/clear":
            cleared = []
            with JOBS_LOCK:
                for j in JOBS.values():
                    if j.state == "queued":
                        j.state = "killed"
                        j.kill_reason = "user"
                        j.ended_at = now()
                        j.save_meta()
                        cleared.append(j.id)
            self._send(200, {"cleared": cleared})
            return
        self._send(404, {"error": "unknown path"})


def write_status_file():
    info = {"agent": "joe-link", "version": VERSION, "port": PORT,
            "watch_ports": [PORT],
            "started_at": now(), "pid": os.getpid(),
            "platform": platform.system(),
            "python": sys.executable}
    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


LOCK_FILE = os.path.join(HERE, "joe-link.lock")
_lock_handle = None


def acquire_instance_lock():
    """Single instance, enforced by an OS file lock held for the
    process lifetime and released by the OS when the process dies
    — airtight on Windows and POSIX, and unlike a bare port bind
    it never false-fires on a TIME_WAIT socket after a restart."""
    global _lock_handle
    try:
        _lock_handle = open(LOCK_FILE, "a+")
        if IS_WIN:
            import msvcrt
            _lock_handle.seek(0)
            msvcrt.locking(_lock_handle.fileno(),
                           msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(_lock_handle.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (OSError, IOError):
        return False


def main():
    global TOKEN
    # Single instance FIRST, before any dead-marking or orphan
    # sweeping. A second launch (an accidental double double-click)
    # must never touch the live agent's jobs — it exits here,
    # cleanly, having done nothing.
    if not acquire_instance_lock():
        print("=" * 60, flush=True)
        print("  JOE LINK IS ALREADY RUNNING.", flush=True)
        print("  This window did nothing and is closing.", flush=True)
        print("=" * 60, flush=True)
        time.sleep(3)
        return
    try:
        srv = ThreadingHTTPServer((BIND, PORT), Handler)
    except OSError:
        print("=" * 60, flush=True)
        print(f"  PORT {PORT} IS TAKEN BY ANOTHER PROGRAM.",
              flush=True)
        print("  Joe Link cannot start. Tell Joe.", flush=True)
        print("=" * 60, flush=True)
        time.sleep(3)
        return
    TOKEN = load_token()
    mark_dead_leftovers()
    load_history()
    sweep_orphans()
    write_status_file()
    threading.Thread(target=worker_loop, daemon=True).start()
    print("=" * 60, flush=True)
    print("  JOE LINK IS LIVE", flush=True)
    print(f"  port {PORT} -- no key needed; Tailscale is the gate",
          flush=True)
    print(f"  Phone dashboard: http://<this PC>:"
          f"{PORT}/dashboard  (no key needed)",
          flush=True)
    print(f"  Live watch page: http://<this PC>:"
          f"{PORT}/watch  (progress view, 2 s refresh)",
          flush=True)
    print("  Close this window to stop it. Nothing auto-reruns.",
          flush=True)
    print("=" * 60, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
