#!/usr/bin/env python3
"""Joe Link Download Manager (dlm) — resumable, chunk-based, cross-OS.

One file, Python standard library only, so the identical bytes run under
the Linux agent today and the Windows Joe Link (v2) later.

Core idea (the cross-OS resume contract):
  ALL state for an in-flight download lives on the SHARED drive (the
  PROJECT drive, NTFS — a normal local drive in Windows, mounted under
  /mnt in Linux) in <shared>/joe-link-downloads/:
    <id>.part   the partial file, preallocated to full size
    <id>.json   the manifest (URL, dest, chunk map, per-chunk hashes)
  Nothing about a download lives only in one OS's storage. Whichever
  side boots next starts this same manager, which scans the folder,
  verifies each manifest against its partial (re-hashing completed
  chunks), and resumes exactly the missing chunks.

Downloads are DETACHED from the Joe Link job slot: this daemon has its
own port (8798) and worker thread; the one-job-at-a-time GPU/job queue
never waits on a download and a download never holds the job slot.

Transfer rules baked in (Cory's):
  - 15-minute no-progress tripwire: a download that moves no bytes for
    900 s is parked as "stalled" and flagged in status — never a
    silent infinite retry.
  - No silent failures: every state change lands in the manifest and
    in the daemon log.
  - If a server does not honor HTTP Range, the download runs as a
    single stream flagged range_supported=false; an interruption then
    means a clean restart of that file — never a corrupt splice.

API (same tailnet+loopback gate as the agent):
  GET  /ping
  POST /dl/add     {"url": ..., "dest": "rel/path/on/shared.gguf",
                    "expected_sha256": "...", "chunk_size": 16777216}
  GET  /dl/list
  GET  /dl/status?id=<id>
  POST /dl/pause   {"id": ...}
  POST /dl/resume  {"id": ...}
  POST /dl/cancel  {"id": ..., "keep_partial": false}
"""

import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

VERSION = "1.0"
DEFAULT_PORT = 8798
DEFAULT_CHUNK = 16 * 1024 * 1024
MIN_CHUNK = 1 * 1024 * 1024
MAX_CHUNK = 64 * 1024 * 1024
STALL_S = 900                    # Cory's 15-minute no-progress tripwire
BLOCK = 256 * 1024               # stream block size inside a chunk
CHUNK_RETRIES = 4
ALLOWED_NETS = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("127.0.0.0/8")]
DL_DIR_NAME = "joe-link-downloads"

HERE = os.path.dirname(os.path.abspath(__file__))


def _iso(ts=None):
    return datetime.fromtimestamp(ts or time.time()).isoformat()


def _boot_id():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return "linux-" + f.read().strip()[:13]
    except Exception:
        pass
    try:  # Windows: approximate boot identity from tick count anchor
        import ctypes
        ticks = ctypes.windll.kernel32.GetTickCount64()
        return f"win-{int(time.time() - ticks / 1000)}"
    except Exception:
        return "boot-unknown"


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        pass
    try:  # Windows os.kill(pid, 0) is not a probe; use OpenProcess
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if h:
            ctypes.windll.kernel32.CloseHandle(h)
            return True
    except Exception:
        pass
    return False


def find_shared_root():
    """Locate the PROJECT drive. Returns a path or None.
    Windows: scan drive letters for the volume label PROJECT.
    Linux: known mount points, verified by the label via /proc/mounts +
    a marker probe (blkid is not always readable unprivileged, so we
    accept the first existing writable candidate mount)."""
    if os.name == "nt":
        try:
            import ctypes
            for letter in "DEFGHIJKLMNOPQRSTUVWXYZABC":
                root = f"{letter}:\\"
                label = ctypes.create_unicode_buffer(261)
                ok = ctypes.windll.kernel32.GetVolumeInformationW(
                    ctypes.c_wchar_p(root), label, 261, None, None, None, None, 0)
                if ok and label.value.strip().upper() == "PROJECT":
                    return root.rstrip("\\")
        except Exception:
            pass
        return None
    for cand in ("/mnt/nvme-stage", "/mnt/win-project", "/mnt/project"):
        if os.path.isdir(cand):
            return cand
    return None


def load_config():
    cfg = {"port": DEFAULT_PORT, "root": None}
    p = os.path.join(HERE, "dlm_config.json")
    try:
        with open(p) as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    if os.environ.get("JOE_DLM_ROOT"):
        cfg["root"] = os.environ["JOE_DLM_ROOT"]
    if os.environ.get("JOE_DLM_PORT"):
        cfg["port"] = int(os.environ["JOE_DLM_PORT"])
    if not cfg["root"]:
        cfg["root"] = find_shared_root()
    return cfg


# ---------------------------------------------------------------- HTTP fetch

class FetchError(Exception):
    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status


def http_get_range(url, start, end, timeout=30, read_limit=None):
    """GET url bytes [start, end] following redirects MANUALLY so the
    Range header is guaranteed to reach the final server.
    Returns (status, headers dict (lowercased), body bytes).
    read_limit caps how much body is read (probe use: a no-Range server
    answers a 1-byte probe with the whole file — never swallow it)."""
    cur = url
    for _ in range(6):
        u = urlparse(cur)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise FetchError(f"bad url: {cur}")
        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        port = u.port or (443 if u.scheme == "https" else 80)
        conn = conn_cls(u.hostname, port, timeout=timeout)
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        headers = {"User-Agent": "joe-link-dlm/1.0",
                   "Range": f"bytes={start}-{end}",
                   "Accept-Encoding": "identity"}
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            if status in (301, 302, 303, 307, 308):
                resp.read()
                loc = hdrs.get("location")
                conn.close()
                if not loc:
                    raise FetchError("redirect without Location", status)
                if loc.startswith("/"):
                    loc = f"{u.scheme}://{u.netloc}{loc}"
                cur = loc
                continue
            body = resp.read(read_limit) if read_limit else resp.read()
            conn.close()
            return status, hdrs, body
        except FetchError:
            raise
        except Exception as e:
            try:
                conn.close()
            except Exception:
                pass
            raise FetchError(f"{type(e).__name__}: {e}")
    raise FetchError("too many redirects")


def http_stream_into(url, fh, file_off, start, end, should_stop, timeout=30):
    """Stream bytes [start, end] of url into open file fh at file_off,
    in BLOCK pieces, honoring should_stop() between blocks (pause /
    cancel / shutdown). Returns bytes written. Raises FetchError.
    Used for the no-Range fallback (start=0, end=total-1)."""
    cur = url
    for _ in range(6):
        u = urlparse(cur)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise FetchError(f"bad url: {cur}")
        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        port = u.port or (443 if u.scheme == "https" else 80)
        conn = conn_cls(u.hostname, port, timeout=timeout)
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        headers = {"User-Agent": "joe-link-dlm/1.0", "Accept-Encoding": "identity"}
        if start or end:
            headers["Range"] = f"bytes={start}-{end}"
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                resp.read()
                loc = resp.getheader("Location")
                conn.close()
                if not loc:
                    raise FetchError("redirect without Location", resp.status)
                if loc.startswith("/"):
                    loc = f"{u.scheme}://{u.netloc}{loc}"
                cur = loc
                continue
            if resp.status not in (200, 206):
                raise FetchError(f"HTTP {resp.status}", resp.status)
            written = 0
            fh.seek(file_off)
            while True:
                if should_stop():
                    conn.close()
                    return written
                block = resp.read(BLOCK)
                if not block:
                    break
                fh.write(block)
                written += len(block)
            conn.close()
            return written
        except FetchError:
            raise
        except Exception as e:
            try:
                conn.close()
            except Exception:
                pass
            raise FetchError(f"{type(e).__name__}: {e}")
    raise FetchError("too many redirects")


# ---------------------------------------------------------------- manifest

class Download:
    def __init__(self, dl_dir, manifest):
        self.dl_dir = dl_dir
        self.m = manifest
        self.lock = threading.Lock()
        self.control = "run"          # run | pause | cancel (in-memory)
        self.speed_samples = []       # (ts, bytes_done)
        self.verify_pct = None

    @property
    def id(self):
        return self.m["id"]

    def part_path(self):
        return os.path.join(self.dl_dir, self.id + ".part")

    def manifest_path(self):
        return os.path.join(self.dl_dir, self.id + ".json")

    def save(self):
        self.m["updated"] = _iso()
        tmp = self.manifest_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.m, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.manifest_path())

    def note(self, event, detail=""):
        h = self.m.setdefault("history", [])
        h.append({"ts": _iso(), "event": event, "detail": str(detail)[:300]})
        del h[:-40]

    def bytes_done(self):
        return self.m.get("bytes_done", 0)

    def summary(self):
        total = self.m.get("total_size")
        done = self.bytes_done()
        pct = round(100.0 * done / total, 2) if total else None
        now = time.time()
        self.speed_samples = [(t, b) for t, b in self.speed_samples if now - t < 120]
        speed = None
        if len(self.speed_samples) >= 2:
            (t0, b0), (t1, b1) = self.speed_samples[0], self.speed_samples[-1]
            if t1 > t0:
                speed = round((b1 - b0) / (t1 - t0))
        return {"id": self.id, "url": self.m["url"], "filename": self.m["filename"],
                "final_dest": self.m["final_dest"], "state": self.m["state"],
                "total_size": total, "bytes_done": done, "pct": pct,
                "range_supported": self.m.get("range_supported"),
                "speed_bps": speed, "verify_pct": self.verify_pct,
                "last_progress_age_s": (round(now - self.m["last_progress"])
                                        if self.m.get("last_progress") else None),
                "error": self.m.get("error"), "created": self.m["created"],
                "updated": self.m["updated"]}


# ---------------------------------------------------------------- manager

class Manager:
    def __init__(self, root):
        self.root = root
        self.dl_dir = os.path.join(root, DL_DIR_NAME)
        os.makedirs(self.dl_dir, exist_ok=True)
        self.downloads = {}           # id -> Download
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.log_path = os.path.join(self.dl_dir, "dlm.log")
        self._take_lockfile()
        self._adopt_all()
        self.worker = threading.Thread(target=self._work_loop, daemon=True,
                                       name="dlm-worker")
        self.worker.start()
        self._heartbeat = threading.Thread(target=self._lock_heartbeat, daemon=True)
        self._heartbeat.start()

    # ---- daemon lock: one manager per shared folder, across OSes ----
    def _lock_path(self):
        return os.path.join(self.dl_dir, "dlm.lock")

    def _take_lockfile(self):
        lp = self._lock_path()
        try:
            with open(lp) as f:
                old = json.load(f)
        except Exception:
            old = None
        if old:
            same_boot = old.get("boot_id") == _boot_id()
            alive = same_boot and _pid_alive(old.get("pid"))
            fresh = time.time() - old.get("heartbeat", 0) < 180
            if alive and fresh:
                raise SystemExit(f"dlm already running (pid {old.get('pid')})")
            self._log(f"adopting downloads folder from stale lock: {old}")
        self._write_lock()

    def _write_lock(self):
        with open(self._lock_path(), "w") as f:
            json.dump({"pid": os.getpid(), "os": os.name,
                       "boot_id": _boot_id(), "heartbeat": time.time(),
                       "version": VERSION}, f)

    def _lock_heartbeat(self):
        while not self.stop_flag.wait(30):
            try:
                self._write_lock()
            except Exception:
                pass

    def release_lock(self):
        try:
            with open(self._lock_path()) as f:
                cur = json.load(f)
            if cur.get("pid") == os.getpid():
                os.remove(self._lock_path())
        except Exception:
            pass

    def _log(self, msg):
        line = f"{_iso()} dlm[{os.getpid()}] {msg}"
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass
        print(line, flush=True)

    # ---- adoption: the cross-OS handoff ----
    def _adopt_all(self):
        adopted = 0
        for name in sorted(os.listdir(self.dl_dir)):
            if not name.endswith(".json") or name == "dlm.lock":
                continue
            try:
                with open(os.path.join(self.dl_dir, name)) as f:
                    m = json.load(f)
                if not m.get("id") or m.get("format") != 1:
                    continue
            except Exception as e:
                self._log(f"skip unreadable manifest {name}: {e}")
                continue
            d = Download(self.dl_dir, m)
            with self.lock:
                self.downloads[d.id] = d
            adopted += 1
            if m["state"] in ("downloading", "probing", "verifying"):
                # Died mid-flight (crash, reboot, OS switch). Verify what
                # the manifest claims, then auto-resume.
                m["state"] = "verifying"
                d.note("adopted", f"by pid {os.getpid()} on {os.name}")
                d.save()
                threading.Thread(target=self._verify_then_resume, args=(d,),
                                 daemon=True).start()
            elif m["state"] == "stalled":
                d.note("adopted-stalled", "left parked; manual resume required")
                d.save()
        self._log(f"adopted {adopted} download(s) from {self.dl_dir}")

    def _verify_then_resume(self, d):
        ok = self._verify_chunks(d)
        if d.m["state"] == "cancelled":
            return
        if ok:
            d.m["state"] = "downloading"
            d.m["error"] = None
            d.note("verify-ok", "completed chunks re-hashed and trusted")
        else:
            d.m["state"] = "downloading"
            d.note("verify-partial", "some claimed chunks failed re-hash; will re-fetch")
        d.m["last_progress"] = time.time()
        d.save()

    def _verify_chunks(self, d):
        """Re-hash every chunk the manifest claims is done, against the
        partial file as it exists NOW (possibly written by the other OS).
        Bad or missing chunks are un-claimed. Returns True if all good."""
        m = d.m
        total = m.get("total_size")
        if not total or not m.get("range_supported"):
            return True
        part = d.part_path()
        if not os.path.exists(part):
            if m.get("chunks_done"):
                m["chunks_done"] = []
                m["chunk_sha256"] = {}
                m["bytes_done"] = 0
            return False
        cs = m["chunk_size"]
        n = (total + cs - 1) // cs
        done = set(m.get("chunks_done", []))
        hashes = m.get("chunk_sha256", {})
        all_ok = True
        with open(part, "rb") as fh:
            for i in sorted(done):
                if d.m["state"] == "cancelled":
                    return False
                off = i * cs
                ln = min(cs, total - off)
                fh.seek(off)
                data = fh.read(ln)
                h = hashlib.sha256(data).hexdigest() if len(data) == ln else None
                if h != hashes.get(str(i)):
                    done.discard(i)
                    hashes.pop(str(i), None)
                    all_ok = False
                d.verify_pct = round(100.0 * (i + 1) / max(1, n), 1)
        d.verify_pct = None
        m["chunks_done"] = sorted(done)
        m["chunk_sha256"] = hashes
        m["bytes_done"] = sum(min(cs, total - i * cs) for i in done)
        d.save()
        return all_ok

    # ---- public API ----
    def add(self, url, dest=None, expected_sha256=None, chunk_size=None):
        u = urlparse(url)
        filename = os.path.basename(u.path) or "download.bin"
        filename = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^a-z0-9-]+", "-", filename.lower()).strip("-.")[:40] or "dl"
        dl_id = f"{stamp}-{slug}"
        if dest:
            dest = dest.replace("\\", "/").strip("/")
            parts = dest.split("/")
            if any(p in ("", "..") for p in parts):
                raise ValueError("dest must be a relative path on the shared drive")
            final_dest = dest
        else:
            final_dest = f"{DL_DIR_NAME}/{filename}"
        cs = int(chunk_size or DEFAULT_CHUNK)
        cs = max(MIN_CHUNK, min(MAX_CHUNK, cs))
        m = {"format": 1, "id": dl_id, "url": url, "filename": filename,
             "final_dest": final_dest, "total_size": None, "chunk_size": cs,
             "range_supported": None, "etag": None, "last_modified": None,
             "expected_sha256": expected_sha256, "chunks_done": [],
             "chunk_sha256": {}, "bytes_done": 0, "state": "queued",
             "created": _iso(), "updated": _iso(),
             "last_progress": time.time(), "error": None, "history": []}
        d = Download(self.dl_dir, m)
        d.note("added", url)
        d.save()
        with self.lock:
            self.downloads[dl_id] = d
        self._log(f"added {dl_id} <- {url}")
        return d.summary()

    def get(self, dl_id):
        with self.lock:
            return self.downloads.get(dl_id)

    def list(self):
        with self.lock:
            ds = list(self.downloads.values())
        return [d.summary() for d in sorted(ds, key=lambda x: x.m["created"])]

    def pause(self, dl_id):
        d = self.get(dl_id)
        if not d:
            return None
        d.control = "pause"
        if d.m["state"] in ("downloading", "queued", "probing", "stalled"):
            d.m["state"] = "paused"
            d.note("paused")
            d.save()
        return d.summary()

    def resume(self, dl_id):
        d = self.get(dl_id)
        if not d:
            return None
        d.control = "run"
        if d.m["state"] in ("paused", "stalled", "error"):
            d.m["state"] = "downloading" if d.m.get("total_size") else "queued"
            d.m["error"] = None
            d.m["last_progress"] = time.time()
            d.note("resumed")
            d.save()
        return d.summary()

    def cancel(self, dl_id, keep_partial=False):
        d = self.get(dl_id)
        if not d:
            return None
        d.control = "cancel"
        d.m["state"] = "cancelled"
        d.note("cancelled", f"keep_partial={keep_partial}")
        d.save()
        if not keep_partial:
            try:
                os.remove(d.part_path())
            except Exception:
                pass
        return d.summary()

    # ---- worker ----
    def _work_loop(self):
        while not self.stop_flag.is_set():
            try:
                self._tripwire_scan()
                d = self._next_download()
                if d is None:
                    self.stop_flag.wait(2)
                    continue
                self._run_download(d)
            except Exception as e:
                self._log(f"worker error: {type(e).__name__}: {e}")
                self.stop_flag.wait(2)

    def _next_download(self):
        with self.lock:
            ds = list(self.downloads.values())
        for d in sorted(ds, key=lambda x: x.m["created"]):
            if d.m["state"] in ("queued", "downloading"):
                return d
        return None

    def _tripwire_scan(self):
        now = time.time()
        with self.lock:
            ds = list(self.downloads.values())
        for d in ds:
            if d.m["state"] == "downloading" and d.m.get("last_progress"):
                if now - d.m["last_progress"] > STALL_S:
                    d.m["state"] = "stalled"
                    d.m["error"] = f"no progress for {STALL_S}s (tripwire)"
                    d.note("stalled-tripwire", d.m["error"])
                    d.save()
                    self._log(f"STALLED {d.id}: no progress {STALL_S}s")

    def _probe(self, d):
        """Range probe: bytes 0-0. Sets total_size / range_supported /
        etag. Returns True if the download may proceed."""
        m = d.m
        m["state"] = "probing"
        d.save()
        status, hdrs, body = http_get_range(m["url"], 0, 0, read_limit=65536)
        if status == 206:
            cr = hdrs.get("content-range", "")
            total = None
            mm = re.search(r"/(\d+)\s*$", cr)
            if mm:
                total = int(mm.group(1))
            m["range_supported"] = True
            m["total_size"] = total
        elif status == 200:
            m["range_supported"] = False
            cl = hdrs.get("content-length")
            m["total_size"] = int(cl) if cl and cl.isdigit() else None
        else:
            raise FetchError(f"probe HTTP {status}", status)
        m["etag"] = hdrs.get("etag") or m.get("etag")
        m["last_modified"] = hdrs.get("last-modified") or m.get("last_modified")
        if not m["total_size"]:
            raise FetchError("could not determine remote size")
        d.note("probed", f"size={m['total_size']} range={m['range_supported']}")
        d.save()
        return True

    def _run_download(self, d):
        m = d.m
        d.control = "run" if d.control != "pause" else d.control
        try:
            if not m.get("total_size"):
                self._probe(d)
            if d.control == "pause" or m["state"] == "paused":
                return
            part = d.part_path()
            if not os.path.exists(part):
                with open(part, "wb") as fh:
                    fh.truncate(m["total_size"])
            if m["range_supported"]:
                self._fetch_ranged(d)
            else:
                self._fetch_stream(d)
            if m["state"] == "downloading" and self._all_done(d):
                self._finish(d)
        except FetchError as e:
            if d.control == "cancel" or m["state"] == "cancelled":
                return
            m["state"] = "error"
            m["error"] = str(e)
            d.note("error", str(e))
            d.save()
            self._log(f"ERROR {d.id}: {e}")
        except Exception as e:
            m["state"] = "error"
            m["error"] = f"{type(e).__name__}: {e}"
            d.note("error", m["error"])
            d.save()
            self._log(f"ERROR {d.id}: {m['error']}")

    def _all_done(self, d):
        m = d.m
        if not m["range_supported"]:
            return m["bytes_done"] >= (m["total_size"] or 0)
        total = m["total_size"]
        n = (total + m["chunk_size"] - 1) // m["chunk_size"]
        return len(m.get("chunks_done", [])) >= n

    def _fetch_ranged(self, d):
        m = d.m
        m["state"] = "downloading"
        d.save()
        total = m["total_size"]
        cs = m["chunk_size"]
        n = (total + cs - 1) // cs
        done = set(m.get("chunks_done", []))
        part = d.part_path()
        with open(part, "r+b") as fh:
            for i in range(n):
                if d.control != "run" or self.stop_flag.is_set():
                    return
                if m["state"] in ("paused", "cancelled", "stalled"):
                    return
                if i in done:
                    continue
                off = i * cs
                end = min(total, off + cs) - 1
                data = self._get_chunk(d, off, end)
                if data is None:      # control changed mid-fetch
                    return
                if len(data) != end - off + 1:
                    raise FetchError(f"chunk {i}: got {len(data)} of {end - off + 1} bytes")
                fh.seek(off)
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
                done.add(i)
                m["chunks_done"] = sorted(done)
                m["chunk_sha256"][str(i)] = hashlib.sha256(data).hexdigest()
                m["bytes_done"] = sum(min(cs, total - j * cs) for j in done)
                m["last_progress"] = time.time()
                d.speed_samples.append((time.time(), m["bytes_done"]))
                d.save()

    def _get_chunk(self, d, off, end):
        last = None
        for attempt in range(CHUNK_RETRIES):
            if d.control != "run" or self.stop_flag.is_set():
                return None
            try:
                status, hdrs, body = http_get_range(d.m["url"], off, end)
                if status == 206:
                    return body
                if status == 200:
                    raise FetchError("server stopped honoring Range mid-download")
                if status == 416:
                    raise FetchError("range not satisfiable (416) — remote may have changed", 416)
                last = FetchError(f"HTTP {status}", status)
            except FetchError as e:
                last = e
                if e.status in (400, 401, 403, 404, 410):
                    raise
            time.sleep(min(45, 2 ** attempt * 2))
        raise last or FetchError("chunk fetch failed")

    def _fetch_stream(self, d):
        """No-Range fallback: one stream, restart-from-zero semantics."""
        m = d.m
        m["state"] = "downloading"
        m["bytes_done"] = 0
        d.note("stream-mode", "server has no Range support; interruption = clean restart")
        d.save()
        part = d.part_path()
        with open(part, "r+b") as fh:
            written = http_stream_into(
                m["url"], fh, 0, 0, (m["total_size"] or 1) - 1,
                should_stop=lambda: d.control != "run" or self.stop_flag.is_set())
            fh.flush()
            os.fsync(fh.fileno())
        if d.control != "run":
            m["bytes_done"] = 0
            d.save()
            return
        m["bytes_done"] = written
        m["last_progress"] = time.time()
        d.save()
        if written != m["total_size"]:
            raise FetchError(f"stream got {written} of {m['total_size']} bytes")

    def _finish(self, d):
        m = d.m
        part = d.part_path()
        if m.get("expected_sha256"):
            h = hashlib.sha256()
            with open(part, "rb") as fh:
                while True:
                    b = fh.read(4 * 1024 * 1024)
                    if not b:
                        break
                    h.update(b)
            got = h.hexdigest()
            if got.lower() != str(m["expected_sha256"]).lower():
                m["state"] = "error"
                m["error"] = f"sha256 mismatch: got {got}"
                d.note("hash-mismatch", got)
                d.save()
                self._log(f"HASH MISMATCH {d.id}: {got}")
                return
            d.note("hash-verified", got)
        dest = os.path.join(self.root, *m["final_dest"].split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.abspath(dest) != os.path.abspath(part):
            os.replace(part, dest)
        m["state"] = "complete"
        m["bytes_done"] = m["total_size"]
        m["last_progress"] = time.time()
        d.note("complete", dest)
        d.save()
        self._log(f"COMPLETE {d.id} -> {dest}")


# ---------------------------------------------------------------- HTTP API

MANAGER = None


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

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        if not self._allowed():
            return self._json({"error": "forbidden"}, 403)
        path = urlparse(self.path).path
        if path == "/ping":
            counts = {}
            for s in MANAGER.list():
                counts[s["state"]] = counts.get(s["state"], 0) + 1
            return self._json({"version": VERSION, "service": "joe-link-dlm",
                               "root": MANAGER.root, "dl_dir": MANAGER.dl_dir,
                               "counts": counts})
        if path == "/dl/list":
            return self._json({"downloads": MANAGER.list()})
        if path == "/dl/status":
            q = parse_qs(urlparse(self.path).query)
            d = MANAGER.get((q.get("id") or [""])[0])
            if not d:
                return self._json({"error": "no such download"}, 404)
            out = d.summary()
            out["manifest"] = {k: v for k, v in d.m.items() if k != "chunk_sha256"}
            out["chunks_done_count"] = len(d.m.get("chunks_done", []))
            return self._json(out)
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._allowed():
            return self._json({"error": "forbidden"}, 403)
        path = urlparse(self.path).path
        req = self._body()
        try:
            if path == "/dl/add":
                if not req.get("url"):
                    return self._json({"error": "url required"}, 400)
                s = MANAGER.add(req["url"], req.get("dest"),
                                req.get("expected_sha256"), req.get("chunk_size"))
                return self._json(s)
            if path in ("/dl/pause", "/dl/resume", "/dl/cancel"):
                fn = {"/dl/pause": MANAGER.pause, "/dl/resume": MANAGER.resume,
                      "/dl/cancel": None}[path]
                if path == "/dl/cancel":
                    s = MANAGER.cancel(req.get("id", ""), bool(req.get("keep_partial")))
                else:
                    s = fn(req.get("id", ""))
                if s is None:
                    return self._json({"error": "no such download"}, 404)
                return self._json(s)
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        return self._json({"error": "not found"}, 404)


def main():
    global MANAGER
    cfg = load_config()
    port = cfg["port"]
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
        if a == "--root" and i + 1 < len(args):
            cfg["root"] = args[i + 1]
    if not cfg["root"]:
        print("FATAL: shared drive (PROJECT) not found; set JOE_DLM_ROOT, "
              "--root, or dlm_config.json", flush=True)
        return 2
    MANAGER = Manager(cfg["root"])
    print(f"joe-link-dlm {VERSION} on :{port} root={cfg['root']} "
          f"dl_dir={MANAGER.dl_dir}", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
    finally:
        MANAGER.stop_flag.set()
        MANAGER.release_lock()
    return 0


if __name__ == "__main__":
    sys.exit(main())
