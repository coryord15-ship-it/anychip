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
#   - Every request needs the shared token (token.txt beside this
#     script; generated on first run). Only Tailscale-range
#     (100.64.0.0/10) and loopback source addresses are accepted.
#   - Kill actually kills: the job's whole process tree.
#   - No autostart. Cory starts this by double-clicking the .bat.
#
# Stdlib only. Runs on Windows (Cory's PC) and Linux (Joe's tests).

import hmac
import json
import os
import platform
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


TOKEN = None  # loaded in main(), AFTER the single-instance bind,
# so a second launch can never regenerate or desync the token
# the live agent is using.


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

    def _guard(self):
        ip = self.client_address[0]
        if not allowed_source(ip):
            self._send(403, {"error": "source not allowed"})
            self.close_connection = True
            return False
        sent = self.headers.get("X-Joe-Token") or ""
        if not hmac.compare_digest(sent, TOKEN):
            self._send(401, {"error": "bad token"})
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
        if not self._guard():
            return
        path = self.path.split("?")[0]
        if path == "/status":
            with JOBS_LOCK:
                queue = [j.id for j in JOBS.values()
                         if j.state == "queued"]
            self._send(200, {
                "agent": "joe-link", "time": now(),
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
    info = {"agent": "joe-link", "port": PORT,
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
    print(f"  port {PORT} -- token in token.txt beside this script",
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
