# math-seat-stage3.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, OFF-LABEL item E9 -- MATH SEAT, Stage 3
# (Cory's go, Dec 9, 2026, 18:18; Stage 1 PASSED:
# switch proven both directions, job
# 20261209-191815-math-seat-stage1; Stage 2 PASSED:
# HPS pitch consumer through the seat matched CPU
# exactly and beat it 9.32x, seat 0.0226 s vs CPU
# 0.2106 s, transfers included, test 88).
#
# QUESTION: Stages 1-2 proved the seat as a switch
# and as a one-shot consumer. Stage 3 is RESIDENT
# mode: can ONE long-lived math-seat process load
# the 5700 XT ONCE and then serve a bounded series
# of mixed jobs -- HPS pitch batches, FFT batches,
# Monte Carlo batches -- honoring the Stage 1 flag
# switch PER JOB, gating every job's correctness,
# and shutting down cleanly through its own handle?
# The deliverable is the PROOF, in one bounded job.
# Nothing here makes any other program depend on
# the seat; residency is proven, not deployed.
#
# RESIDENT DESIGN (stated here, before measuring):
#   TRANSPORT: the parent (this file, stdlib only)
#   launches ONE resident child process with
#   subprocess.Popen -- the ONE Popen exception in
#   this script, required because a resident
#   process by definition outlives a single call;
#   every other child in this file is a bounded
#   subprocess.run utility call, exactly as Stages
#   1-2. Parent and resident speak JSON LINES: one
#   JSON object per line on the resident's stdin
#   (requests), one JSON object per line on its
#   stdout (responses). The resident's stderr is
#   drained by a parent reader thread and relayed
#   as log lines only; it never carries protocol.
#   Two parent reader threads (stdout -> queue,
#   stderr -> log) exist so every read carries a
#   bounded timeout; no parent read can block
#   forever. The resident also mirrors its state
#   to resident-results.json in the run folder
#   after every job, so a hard crash still leaves
#   the earlier jobs on disk.
#   LOAD-ONCE PROOF: the resident's load sequence
#   (torch import, device gate pinning the 5700 XT
#   by name + arch, input build, warmup) runs
#   inline, exactly once, in the resident's main()
#   before the serve loop starts, incrementing a
#   load_events counter on entry. The counter is
#   reported in the ready message, in EVERY job
#   response, and in the shutdown reply.
#   RESIDENT PROVEN requires load_events == 1 in
#   every one of those records. A reload anywhere
#   would increment the counter and fail the
#   proof mechanically -- it cannot pass silently.
#   JOB SERIES (fixed, stated here in advance;
#   sizes vs ROUTE_THRESHOLD_ELEMENTS = 1,000,000,
#   the Stage 1 threshold, unchanged):
#     job1 hps big, live flag: 4096 frames x 8192
#       samples = 33,554,432 elements (Stage 2's
#       workload: synthetic 24 kHz harmonic tones,
#       known ground-truth pitches 75/87/120/200 Hz)
#     job2 fft big, live flag: 8 x 1,048,576 =
#       8,388,608 elements (Stage 1's big FFT)
#     job3 mc big, live flag: 20,000,000 samples
#       (Stage 1's big Monte Carlo pi)
#     job4 hps small, live flag: 32 x 8192 =
#       262,144 elements < threshold -> must route
#       CPU even in resident mode, even if ON
#     job5 fft big, SIMULATED flag: same size as
#       job2, with the opposite flag state forced
#       in-memory only (labeled simulated in every
#       record; the real flag file is never
#       touched) -- this exercises the opposite
#       direction per-job inside the resident
#     job6 mc small, live flag: 200,000 samples
#       < threshold -> must route CPU
#     job7 hps big, live flag: repeat of job1 --
#       the resident must still be serving at the
#       end of the series with load_events == 1
#   FLAG HONORED PER JOB: before EACH job the
#   parent re-reads the flag file (read-only) and
#   the resident ALSO re-reads it (read-only) when
#   the request arrives; both reads are recorded
#   in the job record. For live jobs the effective
#   state is the flag as found at that moment; for
#   job5 it is the labeled in-memory opposite.
#   Routing is route_for() from Stages 1-2,
#   unchanged: GPU only when the effective state
#   is ON AND size >= threshold; otherwise CPU,
#   with the fallback stated in the job record
#   ("seat off: ran on CPU") whenever the effective
#   state is OFF. Flag stability for the whole run
#   is proven by the full-content SHA-256
#   before/after comparison, exactly as Stages 1-2
#   (flag_unchanged_by_run).
#   CORRECTNESS GATES (per job, stated in advance;
#   a job that fails its gate is recorded FAILED,
#   never silently passed, and its timing is
#   withheld from the verdict):
#     HPS: agreement of the routed route vs the
#       CPU route on a stated sample (the first
#       512 frames): median abs diff <= 1.0 Hz AND
#       >= 99% of sample frames within 2.0 Hz
#       (Stage 2 gate 1); PLUS ground truth on the
#       sample's steady frames (synthetic input,
#       so applicable): median abs err <= 2.0 Hz
#       AND >= 95% within 3.0 Hz (Stage 2 gate 2).
#       For a CPU-routed HPS job the agreement
#       half is the CPU route against itself and
#       is recorded as such; the ground-truth half
#       is the real gate there.
#     FFT: cosine >= 0.999 AND rel RMS <= 0.01 vs
#       a CPU FP64 reference round trip (Stage 1
#       rulers, computed in float64).
#     MC: |estimate - pi| <= 0.01 for the big
#       batch, <= 0.05 for the small control
#       (Stage 1 tolerances).
#   HONEST TIMING: the resident measures its load
#   cost ONCE (load_seconds: torch import through
#   warmup complete) and each job's routed-run
#   time separately (job_seconds; HPS seat time
#   includes both transfers, as Stage 2; the
#   correctness-check time is recorded separately
#   as check_seconds and is NOT inside
#   job_seconds). Per GPU-routed job the record
#   also carries a DERIVED one-shot equivalent,
#   load_seconds + job_seconds, labeled derived:
#   a one-shot process pays the measured load cost
#   again for every job -- that is an arithmetic
#   identity from measured parts, NOT a separately
#   measured one-shot run, and it is never stated
#   as one. The aggregate at the end compares
#   resident total (one load + all job times)
#   against that derived one-shot total (one load
#   per GPU-routed job + all job times). Stage 2's
#   recorded numbers (seat 0.0226 s vs CPU 0.2106 s
#   on this HPS batch, test 88) are carried as
#   labeled context only. Stage 3 times each job
#   with ONE timed run after ONE warmup (GPU jobs)
#   instead of Stage 2's median-of-3: the Stage 3
#   claim is residency, not a new speed record --
#   judgment call, flagged for reviewers.
#   CLEAN SHUTDOWN: after the series the parent
#   sends a probe request (must answer pong with
#   load_events == 1 -- proof the resident is
#   alive and still single-loaded), then a
#   shutdown request. The resident replies bye and
#   exits 0 on its own. The parent waits on the
#   child's OWN handle only: graceful wait 30 s,
#   then terminate() on that handle (15 s), then
#   kill() on that handle (15 s) as the documented
#   last resort (item 5's precedent). Proof of
#   exit recorded in the stop report: exit code
#   from the handle, which stop stage sufficed,
#   AND a final probe attempt after exit -- a
#   write to the closed stdin pipe must fail and
#   the stdout reader must have reached EOF; a
#   stopped resident cannot answer. If clean stop
#   is not proven, an otherwise-passing verdict is
#   caveated (RESIDENT WORKS BUT ...). NO process
#   enumeration, NO taskkill / kill-by-name, NO
#   killing anything this script did not start:
#   the only process ever signaled is the resident
#   child, through its own Popen handle.
#
# VERDICT CATEGORIES (stated here, before
# measuring, applied mechanically by the parent
# from the recorded evidence):
#   "RESIDENT PROVEN": load_events == 1 in the
#     ready message, every job response, and the
#     shutdown reply; every job in the fixed series
#     ran and passed its correctness gate; routing
#     honored per job (each job's seat_actually_ran
#     equals the seat the parent independently
#     computes from its own per-job flag read, the
#     job's flag mode, and the threshold -- small
#     jobs CPU, job5 on the simulated-opposite
#     seat); flag_unchanged_by_run is true; the
#     probe answered before shutdown; and the stop
#     report proves a clean stop (graceful bye,
#     exit code 0, post-exit probe unanswered).
#   "RESIDENT WORKS BUT <named shortfall>": the
#     series ran and gated, but a named proof
#     element fell short -- e.g. stop required
#     terminate/kill, post-exit probe not proven,
#     or the flag file changed mid-run so per-job
#     flag evidence is not stable.
#   "WALLED": the device gate fails, the LM
#     Studio gate is not clear, the resident
#     cannot start or dies mid-series, a job's
#     correctness gate fails, routing is violated,
#     load_events != 1, or a deadline is hit. (A
#     failed gate or violated routing is WALLED
#     rather than WORKS BUT because the resident
#     claim is exactly that jobs are served
#     correctly under the switch; a wrong answer
#     or a wrong seat is not a working seat.)
#
# STACK (unchanged, cited not re-litigated): E5
# proved ROCm/HIP torch compute on this card (FFT
# 353 roundtrips/s GPU vs 19 CPU; Monte Carlo pi
# 5.6-5.7e9 samples/s GPU); E5b proved no Vulkan
# route verifies on this PC. Stage 3 is ROCm/HIP
# only, through the same gfx1010 venv.
#
# THE FEATURE FLAG (unchanged from Stages 1-2;
# Cory's Inventions Lab Rule 2: every invention
# behind a feature flag with its fallback as the
# off state; off state = CPU):
#   FLAG PATH (exact, on the PC):
#     D:\YourProject\gpu-driver-research\windows\
#       gfx1010-test\math-seat-flag.txt
#   First line stripped + lowercased: "on" = seat
#   ON; off / missing / empty / unreadable / any
#   other first line = OFF (fail-safe default).
#   THIS SCRIPT NEVER CREATES, DELETES, OR
#   MODIFIES THE FLAG FILE -- read-only, always.
#
# NO SHIP GATE AND NO CATALOG ENTRY: nothing is
# copied anywhere; ship and catalog keys are None
# in RESULT_JSON on every path.
#
# House rules (mirroring math-seat-stage2.py):
# fail-closed LM Studio gate copied from Stage 2
# (clear ONLY on a well-formed HTTP 200, status
# exactly 200, from 127.0.0.1:1298 /api/v0/models
# listing no loaded model, OR a definitive
# connection-refused on that loopback port;
# anything else is indeterminate and aborts);
# environment header (versions reported by the
# resident from inside the gfx1010 venv, GPU name
# + arch, input file names AND sizes -- the inputs
# here are this script and the resident child file
# it writes, both recorded with sizes); GPU
# clock/power sampled at start and end with
# explicit unavailable-with-reason strings on
# EVERY exit path including the LM abort and the
# parent crash handler (never a bare None);
# PROGRESS lines (label/done/total/value);
# RESULT_JSON on every exit path; stdlib-only
# parent; pure ASCII; writes confined to the job
# run folder; no downloads; no network beyond the
# localhost LM Studio check; LM Studio and Unsloth
# state never touched (the gate only reads); the
# flag file is never written or deleted.
#
# DEADLINE ARITHMETIC (agent hard cap 7200 s):
# resident soft deadline 2400 s (checked between
# jobs; the resident refuses new work past it);
# parent per-response timeout 900 s, further
# bounded by a parent job-phase deadline of
# 3000 s measured from resident launch (whichever
# comes first); shutdown waits 30 + 15 + 15 s;
# parent-side bounded extras: LM gate ~5 s, CIM
# driver query 60 s, GPU state sampling 4 calls x
# 60 s x 2 (start + end) = 480 s worst case, plus
# result handling. Total worst case about
# 5 + 60 + 480 + 3000 + 60 + 480 = 4085 s, well
# under the 7200 s cap.
#
# Device gate: the resident pins the RX 5700 XT BY
# NAME (name contains "5700 XT") AND arch
# (gcnArchName gfx1010 or gfx1010:<features>)
# through torch BEFORE any measurement, and fails
# closed otherwise. No other card is ever
# benchmarked; indexes are never assumed.
import errno
import hashlib
import json
import os
import platform
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"
TOTAL_STAGES = 8
RESPONSE_TIMEOUT_S = 900
JOB_PHASE_DEADLINE_S = 3000
SHUTDOWN_GRACE_S = 30
TERMINATE_WAIT_S = 15
KILL_WAIT_S = 15
START = time.time()
GPU_STATE_START = ("unavailable: GPU clock/power "
                   "not sampled yet (initial state; "
                   "no sample taken)")

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
TEST_ROOT = BASE / "gfx1010-test"
TEST_VENV = TEST_ROOT / "venv-gfx1010"
RUN_DIR = TEST_ROOT / ("run-math-seat-stage3-"
                       + time.strftime("%Y%m%d-%H%M%S"))

# The feature flag: exact path + convention are in
# the header. Read-only in this script, always.
FLAG_PATH = TEST_ROOT / "math-seat-flag.txt"

ROUTE_THRESHOLD_ELEMENTS = 1000000

CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    TEST_VENV,
    BASE / "igpu-test" / "venv-igpu",
]

# The fixed job series (stated in the header
# before measuring). Sizes are computed and
# checked against the threshold by both the
# parent and the resident.
JOBS = [
    {"job_id": "job1_hps_big_live",
     "kind": "hps", "size": "big", "flag_mode": "live"},
    {"job_id": "job2_fft_big_live",
     "kind": "fft", "size": "big", "flag_mode": "live"},
    {"job_id": "job3_mc_big_live",
     "kind": "mc", "size": "big", "flag_mode": "live"},
    {"job_id": "job4_hps_small_live",
     "kind": "hps", "size": "small", "flag_mode": "live"},
    {"job_id": "job5_fft_big_simulated",
     "kind": "fft", "size": "big",
     "flag_mode": "simulated"},
    {"job_id": "job6_mc_small_live",
     "kind": "mc", "size": "small", "flag_mode": "live"},
    {"job_id": "job7_hps_big_live_repeat",
     "kind": "hps", "size": "big", "flag_mode": "live"},
]

JOB_ELEMENTS = {
    ("hps", "big"): 4096 * 8192,
    ("hps", "small"): 32 * 8192,
    ("fft", "big"): 8 * 1048576,
    ("mc", "big"): 20000000,
    ("mc", "small"): 200000,
}

# Stage 2's recorded numbers on this HPS batch
# (test 88) -- labeled context only, never used
# as this run's evidence.
STAGE2_CONTEXT = {
    "source": "E9 Stage 2, test 88 (recorded)",
    "hps_big_seat_seconds": 0.0226,
    "hps_big_cpu_seconds": 0.2106,
    "hps_big_speedup": 9.32,
    "note": ("context only: Stage 2 one-shot medians "
             "on the same 4096 x 8192 HPS batch; "
             "Stage 3 measures its own numbers"),
}


def log(msg=""):
    print(msg, flush=True)


def progress(done, total, value):
    print("PROGRESS label=math-seat-stage3 "
          "done=%d total=%d value=%s"
          % (done, total, value), flush=True)


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


def run_capture(exe, args, timeout_s, cwd=None):
    """argv-form only; stdin DEVNULL; bounded
    timeout via subprocess.run. Used ONLY for the
    bounded utility calls (driver CIM query, GPU
    clock/power sampling). The resident child is
    the one Popen exception, documented in the
    header."""
    try:
        p = subprocess.run(
            [str(exe)] + list(args), capture_output=True,
            text=True, stdin=subprocess.DEVNULL,
            timeout=timeout_s,
            cwd=str(cwd) if cwd else None)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = ""
        if e.stdout:
            out += e.stdout.decode("utf-8", "replace") \
                if isinstance(e.stdout, bytes) else e.stdout
        if e.stderr:
            out += e.stderr.decode("utf-8", "replace") \
                if isinstance(e.stderr, bytes) else e.stderr
        return None, out + "\n[TIMEOUT after %ds]" % timeout_s
    except Exception as e:
        return None, "ERROR: %r" % (e,)


def route_for(size, seat_on):
    # The seat routing logic (Stages 1-2, the ONLY
    # place a seat is chosen): GPU only when the
    # seat is on AND the batch is at/above the
    # threshold.
    if seat_on and size >= ROUTE_THRESHOLD_ELEMENTS:
        return "gpu"
    return "cpu"


# ---------------- the feature flag (READ-ONLY) ---
# The flag file is evidence. This function only
# ever opens it for reading. Nothing in this script
# creates, deletes, or modifies it.

def read_flag_state():
    """Returns a record: present (bool), first_line
    (string or an explicit unavailable string),
    content_summary, content_sha256 (SHA-256 of the
    FULL file text, so a same-length edit to any
    line is caught), state ("on" / "off"). Missing,
    empty, unreadable, or any first line other than
    "on" means OFF -- the CPU fallback is the
    fail-safe default."""
    rec = {"path": str(FLAG_PATH), "present": False,
           "first_line": ("unavailable: flag file "
                          "absent"),
           "content_summary": "absent",
           "content_sha256": None,
           "state": "off"}
    try:
        if not FLAG_PATH.is_file():
            return rec
        rec["present"] = True
        text = FLAG_PATH.read_text(
            encoding="utf-8", errors="replace")
        lines = text.splitlines()
        first = lines[0].strip().lower() if lines else ""
        rec["first_line"] = first
        rec["content_summary"] = (
            "present, %d bytes, first line %r"
            % (len(text.encode("utf-8", "replace")),
               first))
        rec["content_sha256"] = hashlib.sha256(
            text.encode("utf-8", "replace")).hexdigest()
        rec["state"] = "on" if first == "on" else "off"
        return rec
    except Exception as e:
        rec["first_line"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["content_summary"] = (
            "present but unreadable: %r" % (e,))
        rec["content_sha256"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["state"] = "off"
        return rec


# ---------------- LM Studio gate ----------------
# Fail-closed gate, copied from
# math-seat-stage2.py / math-seat-stage1.py /
# non-graphics-compute.py (E5). Clear ONLY on a
# well-formed HTTP 200 (status exactly 200; a
# status of None is indeterminate) with no loaded
# model, or a definitive connection-refused on
# 127.0.0.1:1298.

def lm_loaded_models():
    """Returns (status, detail): "loaded" / "clear"
    / "indeterminate". Connection-refused on the
    loopback port counts as "clear" (LM Studio not
    running); every other failure is
    "indeterminate" and callers MUST abort on it."""
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            status_code = getattr(r, "status", None)
            if status_code != 200:
                return "indeterminate", (
                    "LM Studio API returned HTTP %s"
                    % status_code)
            raw = r.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) \
                or not isinstance(data.get("data"), list):
            return "indeterminate", (
                "LM Studio API response malformed: "
                "expected an object with a 'data' list")
        loaded = []
        for m in data["data"]:
            if not isinstance(m, dict):
                return "indeterminate", (
                    "LM Studio API response malformed: "
                    "model entry is not an object")
            if m.get("state") == "loaded":
                loaded.append(m.get("id"))
        if loaded:
            return "loaded", loaded
        return "clear", []
    except urllib.error.HTTPError as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API HTTP error: %r" % (e,))
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
        if isinstance(reason, ConnectionRefusedError) \
                or getattr(reason, "errno", None) in (
                    errno.ECONNREFUSED, 10061):
            log("  LM Studio API unreachable "
                "(connection refused): LM Studio is "
                "not running on %s" % LM_BASE)
            return "clear", []
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API unreachable, state unknown: "
            "%r" % (e,))
    except (TimeoutError, socket.timeout) as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API timed out: %r" % (e,))
    except Exception as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API check failed: %r" % (e,))


# ---------------- environment header ----------------

def registry_display_adapters():
    adapters = []
    try:
        import winreg
    except Exception as e:
        log("  registry adapters: winreg unavailable: %r"
            % (e,))
        return adapters
    try:
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except Exception as e:
        log("  registry adapters: class key unavailable: "
            "%r" % (e,))
        return adapters
    i = 0
    try:
        while len(adapters) < 32:
            try:
                sub = winreg.EnumKey(base, i)
            except OSError:
                break
            i += 1
            try:
                sk = winreg.OpenKey(base, sub)
                try:
                    desc = winreg.QueryValueEx(
                        sk, "DriverDesc")[0]
                    ver = winreg.QueryValueEx(
                        sk, "DriverVersion")[0]
                finally:
                    winreg.CloseKey(sk)
            except Exception:
                continue
            adapters.append({"name": str(desc),
                             "driver": str(ver)})
    finally:
        try:
            winreg.CloseKey(base)
        except Exception:
            pass
    return adapters


def driver_via_cim():
    ps = ("Get-CimInstance Win32_VideoController | "
          "Select-Object Name,DriverVersion,"
          "AdapterRAM,VideoProcessor | Format-List")
    rc, out = run_capture("powershell",
                          ["-NoProfile", "-Command", ps],
                          60)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def print_env_header(flag_rec):
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (parent, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  ROCm/torch versions are reported by the "
        "resident child from inside the gfx1010 "
        "venv (the parent never imports torch).")
    log("  candidate venvs (existence only):")
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s, python=%s)"
            % (v, v.is_dir(),
               py if py.is_file() else "missing"))
    log("  venv under test: %s" % TEST_VENV)
    adapters = registry_display_adapters()
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    log("  expected GPU: AMD Radeon RX 5700 XT "
        "(gfx1010, RDNA1) -- the card under test. "
        "The resident verifies it by NAME (5700 XT) "
        "+ gcnArchName (gfx1010) before any "
        "measurement and fails closed otherwise; "
        "indexes are never assumed.")
    log("  feature flag (read-only): %s" % FLAG_PATH)
    log("  flag as found: present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    log("  run dir (writable): %s" % RUN_DIR)
    log("  deliverables: NONE -- E9 Stage 3 ships "
        "nothing and writes no catalog entry; the "
        "resident-mode proof is the deliverable")
    return {"registry_adapters": adapters,
            "cim_lines": cim_lines}


# ---------------- GPU clock / power ----------------

def find_smi_exes():
    found = []
    for root in (str(TEST_VENV), str(BASE / "venv-rocm10")):
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\amdsmi.exe",
                    r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\rocm-smi.exe",
                    r"Scripts\amdsmi.exe",
                    r"Scripts\rocm-smi.exe"):
            p = os.path.join(root, rel)
            if os.path.exists(p):
                found.append(p)
    return found


def log_gpu_state(tag):
    log("--- GPU clock/power state (%s) ---" % tag)
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the project venvs; "
               "clock + power state cannot be sampled "
               "on this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    captured = []
    for exe in exes:
        for sub in ("showclocks", "metric"):
            rc, out = run_capture(exe, [sub], 60)
            body = (out or "").strip()
            log("  [%s %s rc=%s]" % (exe, sub, rc))
            if body:
                for ln in body.splitlines()[:40]:
                    log("    %s" % ln.rstrip())
                captured.append("%s %s" % (exe, sub))
            else:
                log("    (no output)")
    if captured:
        return "captured via " + "; ".join(captured)
    msg = ("unavailable: amdsmi/rocm-smi executables "
           "were found but produced no clock/power "
           "output")
    log("  GPU clock/power: %s" % msg)
    return msg


def emit_result(summary):
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal line so this job never dies
    silently. ship / catalog keys are None on
    every path (E9 Stage 3 has no ship gate and
    writes no catalog entry). Clock/power fields
    are explicit unavailable-with-reason strings,
    never None."""
    summary.setdefault("ship", None)
    summary.setdefault("catalog_entry", None)
    summary.setdefault("catalog_candidate", None)
    if not summary.get("gpu_state_start"):
        summary["gpu_state_start"] = (
            "unavailable: parent crashed before the "
            "start GPU clock/power state could be "
            "sampled")
    if not summary.get("gpu_state_end"):
        summary["gpu_state_end"] = (
            "unavailable: end GPU clock/power state "
            "not sampled")
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "E9",
            "stage": 3,
            "status": "blocked",
            "ship": None,
            "catalog_entry": None,
            "catalog_candidate": None,
            "gpu_state_start":
                summary.get("gpu_state_start")
                or ("unavailable: parent crashed "
                    "before the start GPU clock/power "
                    "state could be sampled"),
            "gpu_state_end":
                summary.get("gpu_state_end")
                or ("unavailable: end GPU clock/power "
                    "state not sampled"),
            "verdict": ("WALLED: RESULT_JSON serialise "
                        "error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=WALLED: emit_result failed",
              flush=True)



# ---------------- the resident child ----------------
# Runs INSIDE the gfx1010 venv (torch + numpy
# available). Launched ONCE by the parent via
# subprocess.Popen (the one Popen exception in this
# script, documented in the header). Protocol: JSON
# lines on stdin (requests) and stdout (responses);
# all human-readable logging goes to STDERR, which
# the parent drains and relays -- stdout carries
# protocol only. The load sequence runs inline,
# exactly once, before the serve loop; its counter
# is reported in every response. NOTE: embedded
# RESIDENT_CODE by the parent; it must never contain
# a triple-single-quote sequence or a
# triple-double-quote sequence.

RESIDENT_CODE = r'''
# math_seat_stage3_resident.py -- resident child of
# math-seat-stage3.py (item E9, Stage 3). Runs inside
# the gfx1010 venv. Loads the 5700 XT ONCE, then
# serves a bounded series of job requests over
# stdin/stdout JSON lines until a shutdown request.
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SOFT_DEADLINE_S = 2400
T0 = time.time()

ROUTE_THRESHOLD_ELEMENTS = 1000000

# HPS geometry (Stage 2, unchanged).
SAMPLE_RATE = 24000
FRAME_LEN = 8192
BIG_FRAMES = 4096
SMALL_FRAMES = 32
HARMONICS = 5
BAND_LO_HZ = 50.0
BAND_HI_HZ = 400.0
SYNTH_PITCHES_HZ = [75.0, 87.0, 120.0, 200.0]
SYNTH_HARMONICS = 6
SYNTH_DECAY = 0.7
GATE_SAMPLE_FRAMES = 512

# HPS gates (Stage 2 gates 1-2, unchanged).
AGREE_MEDIAN_TOL_HZ = 1.0
AGREE_WITHIN_HZ = 2.0
AGREE_WITHIN_PCT = 99.0
GT_MEDIAN_TOL_HZ = 2.0
GT_WITHIN_HZ = 3.0
GT_WITHIN_PCT = 95.0

# FFT geometry + rulers (Stage 1, unchanged).
FFT_N = 1048576
FFT_BATCH = 8
COSINE_MIN = 0.999
REL_RMS_TOL = 0.01

# Monte Carlo (Stage 1, unchanged).
MC_N = 20000000
MC_SEED = 20261209
MC_ABS_TOL = 0.01
MC_CHUNK = 5000000
SMALL_MC_N = 200000
SMALL_MC_ABS_TOL = 0.05
SMALL_MC_CHUNK = 200000

LOAD_EVENTS = 0


def log(msg=""):
    print(msg, file=sys.stderr, flush=True)


def progress(done, total, value):
    print("PROGRESS label=math-seat-stage3-resident "
          "done=%d total=%d value=%s"
          % (done, total, value),
          file=sys.stderr, flush=True)


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def deadline_hit():
    return time.time() - T0 > SOFT_DEADLINE_S


def route_for(size, seat_on):
    if seat_on and size >= ROUTE_THRESHOLD_ELEMENTS:
        return "gpu"
    return "cpu"


def read_flag(flag_path):
    # READ-ONLY. Never creates, deletes, or writes
    # the flag file. Missing / empty / unreadable /
    # any first line other than "on" means OFF.
    # content_sha256 is a SHA-256 of the FULL file
    # text (Stage 1-2 convention).
    rec = {"path": flag_path, "present": False,
           "first_line": ("unavailable: flag file "
                          "absent"),
           "content_summary": "absent",
           "content_sha256": None,
           "state": "off"}
    try:
        p = Path(flag_path)
        if not p.is_file():
            return rec
        rec["present"] = True
        text = p.read_text(encoding="utf-8",
                           errors="replace")
        lines = text.splitlines()
        first = lines[0].strip().lower() if lines else ""
        rec["first_line"] = first
        rec["content_summary"] = (
            "present, %d bytes, first line %r"
            % (len(text.encode("utf-8", "replace")),
               first))
        rec["content_sha256"] = hashlib.sha256(
            text.encode("utf-8", "replace")).hexdigest()
        rec["state"] = "on" if first == "on" else "off"
        return rec
    except Exception as e:
        rec["first_line"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["content_summary"] = (
            "present but unreadable: %r" % (e,))
        rec["content_sha256"] = (
            "unavailable: flag file read failed: %r"
            % (e,))
        rec["state"] = "off"
        return rec


def build_synthetic(np):
    # Stage 2 fallback input, used here as the
    # stated input (synthetic by design in Stage 3:
    # the resident proof needs known ground truth
    # on every run, and Stage 2 already proved the
    # consumer on this exact synthetic workload;
    # recorded as synthetic, never dressed up).
    # Frame-by-frame harmonic tones, BIG_FRAMES in
    # equal pitch blocks, pure single-pitch frames.
    per_block = BIG_FRAMES // len(SYNTH_PITCHES_HZ)
    t = np.arange(FRAME_LEN, dtype=np.float64) \
        / float(SAMPLE_RATE)
    frames = np.empty((BIG_FRAMES, FRAME_LEN),
                      dtype=np.float32)
    gt = [0.0] * BIG_FRAMES
    steady = [True] * BIG_FRAMES
    chunk = 256
    for start in range(0, BIG_FRAMES, chunk):
        stop = min(start + chunk, BIG_FRAMES)
        for i in range(start, stop):
            block = min(i // per_block,
                        len(SYNTH_PITCHES_HZ) - 1)
            f0 = SYNTH_PITCHES_HZ[block]
            gt[i] = f0
            if i % per_block == 0:
                steady[i] = False
            sig = np.zeros(FRAME_LEN, dtype=np.float64)
            for k in range(1, SYNTH_HARMONICS + 1):
                sig += (SYNTH_DECAY ** (k - 1)) * np.sin(
                    2.0 * math.pi * k * f0 * t)
            frames[i] = (0.5 * sig).astype(np.float32)
    return frames, gt, steady


def hps_product_np(np, mag):
    nbins = mag.shape[1]
    out_len = (nbins + HARMONICS - 1) // HARMONICS
    prod = mag[:, :out_len].copy()
    for h in range(2, HARMONICS + 1):
        dec = mag[:, ::h]
        prod = prod * dec[:, :out_len]
    return prod


def hps_product_torch(torch, mag):
    nbins = mag.shape[1]
    out_len = (nbins + HARMONICS - 1) // HARMONICS
    prod = mag[:, :out_len].clone()
    for h in range(2, HARMONICS + 1):
        dec = mag[:, ::h]
        prod = prod * dec[:, :out_len]
    return prod


def peak_pick(np, prod, sample_rate):
    # Stage 2 shared peak pick: ONE code path for
    # both routes (band peak + parabolic
    # interpolation on log HPS).
    bin_hz = float(sample_rate) / float(FRAME_LEN)
    kmin = int(math.ceil(BAND_LO_HZ / bin_hz))
    kmax = int(math.floor(BAND_HI_HZ / bin_hz))
    kmax = min(kmax, prod.shape[1] - 2)
    kmin = max(kmin, 1)
    band = prod[:, kmin:kmax + 1]
    peak_rel = np.argmax(band, axis=1)
    pitches = []
    for i in range(prod.shape[0]):
        k = kmin + int(peak_rel[i])
        delta = 0.0
        if 1 <= k < prod.shape[1] - 1:
            a = math.log(max(float(prod[i, k - 1]), 1e-30))
            b = math.log(max(float(prod[i, k]), 1e-30))
            c = math.log(max(float(prod[i, k + 1]), 1e-30))
            denom = a - 2.0 * b + c
            if denom != 0.0:
                delta = 0.5 * (a - c) / denom
                if delta > 1.0:
                    delta = 1.0
                if delta < -1.0:
                    delta = -1.0
        pitches.append((k + delta) * bin_hz)
    return pitches


def diff_stats(np, a, b):
    d = np.abs(np.asarray(a, dtype=np.float64)
               - np.asarray(b, dtype=np.float64))
    return {"median_abs_hz": float(np.median(d)),
            "mean_abs_hz": float(np.mean(d)),
            "max_abs_hz": float(np.max(d)),
            "pct_within_2hz": float(
                100.0 * np.mean(d <= AGREE_WITHIN_HZ)),
            "n_frames": int(len(d))}


def gt_stats(np, pitches, gt, steady):
    errs = [abs(p - g) for p, g, s
            in zip(pitches, gt, steady) if s]
    d = np.asarray(errs, dtype=np.float64)
    return {"median_abs_err_hz": float(np.median(d)),
            "mean_abs_err_hz": float(np.mean(d)),
            "max_abs_err_hz": float(np.max(d)),
            "pct_within_3hz": float(
                100.0 * np.mean(d <= GT_WITHIN_HZ)),
            "n_steady_frames": int(len(d))}


def rulers(torch, got, ref):
    # Stage 1 FFT rulers, computed in float64 on
    # CPU against a CPU FP64 reference.
    a = got.detach().cpu().to(torch.float64).ravel()
    b = ref.detach().cpu().to(torch.float64).ravel()
    diff = a - b
    rms_err = float(torch.sqrt(torch.mean(diff * diff)))
    rms_ref = float(torch.sqrt(torch.mean(b * b)))
    rel = (rms_err / rms_ref) if rms_ref > 0 else None
    denom = float(torch.linalg.vector_norm(a)
                  * torch.linalg.vector_norm(b))
    cos = float(torch.dot(a, b) / denom) \
        if denom > 0 else None
    ok = (cos is not None and cos >= COSINE_MIN
          and rel is not None and rel <= REL_RMS_TOL)
    return {"cosine": cos, "rel_rms": rel,
            "rms_err": rms_err, "rms_ref": rms_ref,
            "pass": bool(ok)}


def main():
    global LOAD_EVENTS
    env_dir = sys.argv[1]
    out_path = sys.argv[2]
    run_dir = Path(sys.argv[3])
    flag_path = sys.argv[4]
    expect_root = Path(env_dir).resolve()
    log("math seat stage3 resident env_dir=%s" % env_dir)
    log("run dir: %s" % run_dir)
    log("flag path (read-only): %s" % flag_path)
    state = {"env_dir": env_dir,
             "run_dir": str(run_dir),
             "flag_path": flag_path,
             "route_threshold_elements":
                 ROUTE_THRESHOLD_ELEMENTS,
             "jobs": {},
             "ship": None, "catalog_entry": None,
             "catalog_candidate": None}

    def save():
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, out_path)

    def fatal(reason):
        state["fatal"] = reason
        save()
        send({"type": "fatal", "reason": reason,
              "load_events": LOAD_EVENTS})
        log("FATAL: %s" % reason)
        return 13

    save()

    # ---------- load ONCE -------------------------
    # The ONLY load sequence in this process. It
    # increments LOAD_EVENTS on entry; the counter
    # rides in every response, so any reload would
    # be visible in the record and fail the proof.
    LOAD_EVENTS += 1
    load_t0 = time.perf_counter()
    breakdown = {}
    t = time.perf_counter()
    try:
        import torch
    except Exception as e:
        return fatal("torch import failed in the "
                     "gfx1010 venv: %r" % (e,))
    try:
        import numpy as np
    except Exception as e:
        return fatal("numpy import failed in the "
                     "gfx1010 venv (no honest input "
                     "or CPU-route path): %r" % (e,))
    breakdown["import_seconds"] = time.perf_counter() - t
    state["torch_version"] = torch.__version__
    state["numpy_version"] = np.__version__
    try:
        state["hip_version"] = torch.version.hip
    except Exception:
        state["hip_version"] = (
            "unavailable: torch.version.hip raised")
    try:
        tfile = Path(torch.__file__).resolve()
        try:
            tfile.relative_to(expect_root)
            state["torch_under_venv"] = True
        except ValueError:
            state["torch_under_venv"] = False
    except Exception:
        state["torch_under_venv"] = False
    try:
        state["cpu_threads"] = torch.get_num_threads()
    except Exception:
        state["cpu_threads"] = (
            "unavailable: torch.get_num_threads raised")

    # Device gate: pin the 5700 XT by NAME + arch
    # BEFORE any measurement; fail closed otherwise.
    t = time.perf_counter()
    if not torch.cuda.is_available():
        return fatal("torch reports no HIP/CUDA "
                     "device available")
    dev_idx = None
    dev_name = None
    dev_arch = None
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, "gcnArchName", None)
        devices.append({"index": i,
                        "name": props.name,
                        "arch": arch,
                        "total_bytes":
                            int(props.total_memory)})
        if "5700 XT" in props.name \
                and (arch == "gfx1010"
                     or (isinstance(arch, str)
                         and arch.startswith(
                             "gfx1010:"))):
            dev_idx = i
            dev_name = props.name
            dev_arch = arch
    state["devices_seen"] = devices
    if dev_idx is None:
        return fatal(
            "device gate failed: no HIP device named "
            "5700 XT with arch gfx1010 (or "
            "gfx1010:<features>); refusing to "
            "benchmark any other card (saw: %s)"
            % (devices,))
    dev = torch.device("cuda", dev_idx)
    torch.cuda.set_device(dev_idx)
    total_vram = int(torch.cuda.get_device_properties(
        dev_idx).total_memory)
    state["device"] = {"index": dev_idx,
                       "name": dev_name,
                       "arch": dev_arch,
                       "total_vram_bytes": total_vram}
    breakdown["device_gate_seconds"] = \
        time.perf_counter() - t
    log("device gate PASS: pinned %s (index %d, arch "
        "%s, VRAM %.2f GiB) BEFORE any measurement"
        % (dev_name, dev_idx, dev_arch,
           total_vram / float(1024 ** 3)))

    def sync():
        torch.cuda.synchronize(dev_idx)

    # Shared inputs, built once at load (Stage 2
    # convention: input build is not job time).
    t = time.perf_counter()
    frames_np, ground_truth, steady_mask = \
        build_synthetic(np)
    frames_t = torch.from_numpy(frames_np)
    small_np = np.ascontiguousarray(
        frames_np[:SMALL_FRAMES])
    n_idx = np.arange(FRAME_LEN, dtype=np.float64)
    window_np = (0.5 - 0.5 * np.cos(
        2.0 * math.pi * n_idx / float(FRAME_LEN))
        ).astype(np.float32)
    window_t = torch.from_numpy(window_np)
    window_dev = window_t.to(dev)
    breakdown["input_build_seconds"] = \
        time.perf_counter() - t
    state["input"] = {
        "source": "synthetic",
        "note": ("synthetic harmonic tones with "
                 "known ground-truth pitches, built "
                 "once at load; Stage 2 proved this "
                 "consumer on this workload (test 88)"),
        "pitches_hz": SYNTH_PITCHES_HZ,
        "sample_rate_hz": SAMPLE_RATE,
        "frame_len": FRAME_LEN,
        "big_frames": BIG_FRAMES,
        "small_frames": SMALL_FRAMES}

    # Warmup: one small seat-route pass so kernel
    # load / first-touch costs land in the load
    # figure, not in job1.
    t = time.perf_counter()
    _x = torch.from_numpy(small_np).to(dev)
    _mag = torch.abs(torch.fft.rfft(
        _x * window_dev, dim=1))
    _prod = hps_product_torch(torch, _mag)
    _ = _prod.detach().cpu().numpy()
    sync()
    del _x, _mag, _prod
    breakdown["warmup_seconds"] = time.perf_counter() - t
    load_seconds = time.perf_counter() - load_t0
    state["load_events"] = LOAD_EVENTS
    state["load_seconds"] = load_seconds
    state["load_breakdown_seconds"] = breakdown
    save()
    log("load complete: load_events=%d load_seconds="
        "%.4f (import %.4f, device gate %.4f, input "
        "build %.4f, warmup %.4f)"
        % (LOAD_EVENTS, load_seconds,
           breakdown["import_seconds"],
           breakdown["device_gate_seconds"],
           breakdown["input_build_seconds"],
           breakdown["warmup_seconds"]))
    send({"type": "ready",
          "load_events": LOAD_EVENTS,
          "load_seconds": load_seconds,
          "load_breakdown_seconds": breakdown,
          "device": state["device"],
          "torch_version": state["torch_version"],
          "hip_version": state["hip_version"],
          "numpy_version": state["numpy_version"],
          "torch_under_venv": state["torch_under_venv"],
          "cpu_threads": state["cpu_threads"]})
    progress(1, 9, "resident-ready")

    # ---------- the routes ------------------------

    def cpu_route(frames, reps):
        totals = []
        last = None
        for _ in range(reps):
            t0 = time.perf_counter()
            mag = np.abs(np.fft.rfft(
                frames * window_np, axis=1))
            prod = hps_product_np(np, mag)
            pitches = peak_pick(np, prod, SAMPLE_RATE)
            totals.append(time.perf_counter() - t0)
            last = pitches
        return last, totals

    def seat_route(frames_t_in):
        t_all = time.perf_counter()
        x = frames_t_in.to(dev)
        sync()
        mag = torch.abs(torch.fft.rfft(
            x * window_dev, dim=1))
        prod_t = hps_product_torch(torch, mag)
        prod = prod_t.detach().cpu().numpy()
        sync()
        pitches = peak_pick(np, prod, SAMPLE_RATE)
        total = time.perf_counter() - t_all
        del x, mag, prod_t
        return pitches, total

    def job_hps(seat, size):
        # Returns (record, gate_pass). One warmup +
        # one timed run on the routed route (Stage 3
        # timing convention, stated in the header);
        # correctness check timed separately.
        nframes = BIG_FRAMES if size == "big" \
            else SMALL_FRAMES
        rec = {"kind": "hps", "size": size,
               "frames": nframes, "frame_len": FRAME_LEN,
               "elements": nframes * FRAME_LEN,
               "routed_seat": seat}
        frames = frames_np if size == "big" else small_np
        ft_in = frames_t if size == "big" \
            else torch.from_numpy(small_np)
        if seat == "gpu":
            seat_route(ft_in)
            pitches, secs = seat_route(ft_in)
            rec["seat_actually_ran"] = "gpu"
        else:
            _w, _t = cpu_route(frames, 1)
            pitches, totals = cpu_route(frames, 1)
            secs = totals[0]
            rec["seat_actually_ran"] = "cpu"
        # NOTE: secs is NOT published yet. The
        # timing is published as job_seconds only
        # if the correctness gate below passes; on
        # gate failure it is withheld (the FFT/MC
        # pattern), so no aggregate can pick it up.
        # Correctness: agreement vs the CPU route on
        # the stated sample + ground truth on the
        # sample steady frames. For a CPU-routed job
        # the agreement half is CPU vs itself and is
        # recorded as such; ground truth is the gate.
        t = time.perf_counter()
        ns = min(GATE_SAMPLE_FRAMES, nframes)
        sample_np = np.ascontiguousarray(frames[:ns])
        cpu_sample, _ct = cpu_route(sample_np, 1)
        routed_sample = pitches[:ns]
        ag = diff_stats(np, routed_sample, cpu_sample)
        ag["sample_frames"] = ns
        ag["basis"] = ("routed route vs CPU route on "
                       "the first %d frames" % ns) \
            if seat == "gpu" else (
                "CPU route vs itself (the routed "
                "route IS the CPU route); recorded "
                "as such, ground truth is the "
                "operative gate")
        gt = gt_stats(np, routed_sample,
                      ground_truth[:ns],
                      steady_mask[:ns])
        rec["check_seconds"] = time.perf_counter() - t
        rec["agreement_sample"] = ag
        rec["ground_truth_sample"] = gt
        ag_ok = (ag["median_abs_hz"]
                 <= AGREE_MEDIAN_TOL_HZ
                 and ag["pct_within_2hz"]
                 >= AGREE_WITHIN_PCT)
        gt_ok = (gt["median_abs_err_hz"]
                 <= GT_MEDIAN_TOL_HZ
                 and gt["pct_within_3hz"]
                 >= GT_WITHIN_PCT)
        rec["gate"] = {"agreement_pass": bool(ag_ok),
                       "ground_truth_pass": bool(gt_ok),
                       "pass": bool(ag_ok and gt_ok)}
        if rec["gate"]["pass"]:
            rec["job_seconds"] = secs
            timing_str = "%.4f s" % secs
        else:
            rec["timing_withheld"] = (
                "correctness gate failed; timing "
                "withheld from the verdict and the "
                "aggregates")
            timing_str = "timing withheld"
        log("    HPS %s on %s: %s; agreement "
            "median %.4f Hz / %.2f%% within %.1f Hz; "
            "GT median err %.4f Hz / %.2f%% within "
            "%.1f Hz -> gate %s"
            % (size, rec["seat_actually_ran"],
               timing_str,
               ag["median_abs_hz"], ag["pct_within_2hz"],
               AGREE_WITHIN_HZ, gt["median_abs_err_hz"],
               gt["pct_within_3hz"], GT_WITHIN_HZ,
               "PASS" if rec["gate"]["pass"] else "FAIL"))
        return rec

    def job_fft(seat, size):
        # Stage 1 big FFT (the series has no small
        # FFT; size is always big here).
        n = FFT_N
        batch = FFT_BATCH
        rec = {"kind": "fft", "size": size, "n": n,
               "batch": batch,
               "elements": n * batch,
               "dtype": "float32",
               "op": "rfft then irfft round trip",
               "routed_seat": seat}
        g = torch.Generator(device="cpu")
        g.manual_seed(MC_SEED)
        x64 = torch.randn(batch, n, generator=g,
                          dtype=torch.float64)
        ref = torch.fft.irfft(torch.fft.rfft(x64),
                              n=n, dim=-1)
        x32 = x64.to(torch.float32)
        if seat == "gpu":
            x_run = x32.to(dev)
        else:
            x_run = x32
        rec["seat_actually_ran"] = (
            "gpu" if x_run.device.type == "cuda"
            else "cpu")
        t = time.perf_counter()
        got = torch.fft.irfft(torch.fft.rfft(x_run),
                              n=n, dim=-1)
        if seat == "gpu":
            sync()
        m = rulers(torch, got, ref)
        rec["check_seconds"] = time.perf_counter() - t
        rec["correctness"] = m
        rec["gate"] = {"pass": bool(m["pass"])}
        del got
        if seat == "gpu":
            sync()
        log("    FFT %d x %d on %s: cosine=%s "
            "rel_rms=%s -> gate %s"
            % (batch, n, rec["seat_actually_ran"],
               ("%.9f" % m["cosine"])
               if m["cosine"] is not None else "None",
               ("%.6e" % m["rel_rms"])
               if m["rel_rms"] is not None else "None",
               "PASS" if m["pass"] else "FAIL"))
        if not m["pass"]:
            rec["timing_withheld"] = (
                "correctness gate failed; workload "
                "not timed for the verdict")
            del x_run, x32, x64, ref
            return rec

        def run_fft():
            return torch.fft.irfft(
                torch.fft.rfft(x_run), n=n, dim=-1)

        if seat == "gpu":
            run_fft()
            sync()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            timed_out = run_fft()
            e_ev.record()
            e_ev.synchronize()
            ms = float(s_ev.elapsed_time(e_ev))
            timed_secs = ms / 1000.0
        else:
            run_fft()
            t0 = time.perf_counter()
            timed_out = run_fft()
            timed_secs = time.perf_counter() - t0
        # The TIMED run's output is gated too, with
        # the same rulers against the same FP64
        # reference; a timed-run gate failure fails
        # the job and withholds its timing.
        mt = rulers(torch, timed_out, ref)
        rec["correctness_timed"] = mt
        del timed_out
        log("    FFT timed run on %s: cosine=%s "
            "rel_rms=%s -> timed gate %s"
            % (rec["seat_actually_ran"],
               ("%.9f" % mt["cosine"])
               if mt["cosine"] is not None else "None",
               ("%.6e" % mt["rel_rms"])
               if mt["rel_rms"] is not None else "None",
               "PASS" if mt["pass"] else "FAIL"))
        if not mt["pass"]:
            rec["gate"] = {"pass": False,
                           "timed_pass": False}
            rec["timing_withheld"] = (
                "timed-run correctness gate failed; "
                "timing withheld from the verdict "
                "and the aggregates")
            del x_run, x32, x64, ref
            if seat == "gpu":
                sync()
            return rec
        rec["gate"]["timed_pass"] = True
        rec["job_seconds"] = timed_secs
        rec["roundtrips_per_s"] = 1.0 / rec["job_seconds"]
        del x_run, x32, x64, ref
        if seat == "gpu":
            sync()
        return rec

    def job_mc(seat, size):
        n = MC_N if size == "big" else SMALL_MC_N
        tol = MC_ABS_TOL if size == "big" \
            else SMALL_MC_ABS_TOL
        chunk = MC_CHUNK if size == "big" \
            else SMALL_MC_CHUNK
        rec = {"kind": "mc", "size": size, "n": n,
               "seed": MC_SEED, "abs_tol": tol,
               "elements": n,
               "op": ("torch.rand points in the unit "
                      "square, count x^2 + y^2 <= 1, "
                      "estimate 4 * count / n; "
                      "generation inside the timing"),
               "routed_seat": seat}
        p_hit = math.pi / 4.0
        rec["sigma_theoretical"] = \
            4.0 * math.sqrt(p_hit * (1.0 - p_hit) / n)

        def mc_run():
            gen = torch.Generator(
                device=dev if seat == "gpu" else "cpu")
            gen.manual_seed(MC_SEED)
            inside = 0
            done = 0
            while done < n:
                cnt = min(chunk, n - done)
                if seat == "gpu":
                    x = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32, device=dev)
                    y = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32, device=dev)
                else:
                    x = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32)
                    y = torch.rand(
                        cnt, generator=gen,
                        dtype=torch.float32)
                inside += int(((x * x + y * y) <= 1.0
                               ).sum().item())
                done += cnt
            if seat == "gpu":
                sync()
            return 4.0 * inside / float(n)

        rec["seat_actually_ran"] = seat
        t = time.perf_counter()
        est_check = mc_run()
        rec["check_seconds"] = time.perf_counter() - t
        err = abs(est_check - math.pi)
        rec["check_estimate"] = est_check
        rec["correctness"] = {
            "pass": bool(err <= tol),
            "abs_err": err,
            "tolerance": tol,
            "note": ("statistical gate stated in "
                     "the header in advance")}
        rec["gate"] = {"pass": bool(err <= tol)}
        log("    MC pi n=%d on %s: est %.6f err %.6f "
            "tol %g sigma %.6f -> gate %s"
            % (n, seat, est_check, err, tol,
               rec["sigma_theoretical"],
               "PASS" if rec["gate"]["pass"] else "FAIL"))
        if not rec["gate"]["pass"]:
            rec["timing_withheld"] = (
                "statistical gate failed; timed run "
                "not performed for the verdict")
            return rec
        t0 = time.perf_counter()
        est_timed = mc_run()
        timed_secs = time.perf_counter() - t0
        rec["estimate"] = est_timed
        rec["abs_err_timed"] = abs(est_timed - math.pi)
        # The TIMED estimate is gated too: the job
        # passes only if BOTH the check estimate and
        # the timed estimate are within tolerance;
        # a timed-gate failure withholds the timing.
        timed_ok = bool(rec["abs_err_timed"] <= tol)
        rec["correctness"]["timed_pass"] = timed_ok
        rec["correctness"]["abs_err_timed"] = \
            rec["abs_err_timed"]
        rec["gate"] = {"pass": bool(timed_ok),
                       "timed_pass": timed_ok}
        log("    MC timed run n=%d on %s: est %.6f "
            "err %.6f tol %g -> timed gate %s"
            % (n, seat, est_timed,
               rec["abs_err_timed"], tol,
               "PASS" if timed_ok else "FAIL"))
        if not timed_ok:
            rec["timing_withheld"] = (
                "timed-run statistical gate failed; "
                "timing withheld from the verdict "
                "and the aggregates")
            return rec
        rec["job_seconds"] = timed_secs
        rec["samples_per_s"] = n / rec["job_seconds"]
        return rec

    def run_job(req):
        job_id = req.get("job_id")
        kind = req.get("kind")
        size = req.get("size")
        flag_mode = req.get("flag_mode")
        rec = {"job_id": job_id, "kind": kind,
               "size": size, "flag_mode": flag_mode,
               "load_events": LOAD_EVENTS}
        # Per-job flag read (read-only): the
        # resident re-reads the flag as each request
        # arrives; the parent records its own read
        # alongside.
        flag_rec = read_flag(flag_path)
        rec["flag_read_by_resident"] = flag_rec
        live_on = (flag_rec["state"] == "on")
        if flag_mode == "simulated":
            eff_on = not live_on
            rec["flag_state_source"] = (
                "simulated flag state (in-memory "
                "override only; the real flag file "
                "was not touched)")
            rec["simulated"] = True
        else:
            eff_on = live_on
            rec["flag_state_source"] = (
                "flag file as found on disk "
                "(read-only), re-read for this job")
            rec["simulated"] = False
        rec["flag_state_in_force"] = (
            "on" if eff_on else "off")
        elements = None
        if kind == "hps":
            elements = (BIG_FRAMES if size == "big"
                        else SMALL_FRAMES) * FRAME_LEN
        elif kind == "fft":
            elements = FFT_N * FFT_BATCH
        elif kind == "mc":
            elements = MC_N if size == "big" \
                else SMALL_MC_N
        rec["elements"] = elements
        seat = route_for(elements, eff_on)
        rec["mandated_seat"] = seat
        if not eff_on:
            rec["fallback_statement"] = (
                "seat off: ran on CPU")
        log("  job %s: kind=%s size=%s elements=%s "
            "flag(live)=%s mode=%s effective=%s -> "
            "seat %s"
            % (job_id, kind, size, elements,
               flag_rec["state"], flag_mode,
               rec["flag_state_in_force"], seat))
        if kind == "hps":
            work = job_hps(seat, size)
        elif kind == "fft":
            work = job_fft(seat, size)
        elif kind == "mc":
            work = job_mc(seat, size)
        else:
            work = {"gate": {"pass": False},
                    "error": "unknown kind %r" % (kind,)}
        rec.update(work)
        rec["load_events"] = LOAD_EVENTS
        if rec.get("seat_actually_ran") == "gpu" \
                and rec.get("job_seconds") is not None:
            rec["one_shot_equivalent_seconds_derived"] = (
                state["load_seconds"] + rec["job_seconds"])
            rec["one_shot_equivalent_basis"] = (
                "derived: measured load_seconds + "
                "this job_seconds; a one-shot process "
                "pays the load cost again per job. "
                "Arithmetic from measured parts, NOT "
                "a separately measured one-shot run.")
        state["jobs"][job_id] = rec
        save()
        return rec

    # ---------- serve loop ------------------------
    jobs_done = 0
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            send({"type": "error",
                  "reason": "unparsable request: %r" % (e,),
                  "load_events": LOAD_EVENTS})
            continue
        rtype = req.get("type")
        if rtype == "job":
            if deadline_hit():
                send({"type": "error",
                      "fatal": True,
                      "job_id": req.get("job_id"),
                      "reason": ("resident soft "
                                 "deadline (%d s) hit "
                                 "before this job"
                                 % SOFT_DEADLINE_S),
                      "load_events": LOAD_EVENTS})
                continue
            try:
                rec = run_job(req)
            except Exception as e:
                import traceback
                traceback.print_exc(file=sys.stderr)
                send({"type": "error", "fatal": True,
                      "job_id": req.get("job_id"),
                      "reason": "job raised: %r" % (e,),
                      "load_events": LOAD_EVENTS})
                continue
            jobs_done += 1
            resp = {"type": "job_result"}
            resp.update(rec)
            send(resp)
            progress(1 + jobs_done, 9,
                     "job-done-%s" % req.get("job_id"))
        elif rtype == "probe":
            send({"type": "pong",
                  "load_events": LOAD_EVENTS,
                  "jobs_served": jobs_done,
                  "elapsed_s": time.time() - T0})
        elif rtype == "shutdown":
            gpu_jobs = 0
            gpu_jobs_timed = 0
            jobs_total = 0.0
            for r in state["jobs"].values():
                if r.get("job_seconds") is not None:
                    jobs_total += r["job_seconds"]
                    if r.get("seat_actually_ran") \
                            == "gpu":
                        gpu_jobs_timed += 1
                if r.get("seat_actually_ran") == "gpu":
                    gpu_jobs += 1
            agg = {
                "load_seconds": state["load_seconds"],
                "load_events": LOAD_EVENTS,
                "jobs_served": jobs_done,
                "gpu_jobs": gpu_jobs,
                "gpu_jobs_with_timing": gpu_jobs_timed,
                "sum_job_seconds": jobs_total,
                "resident_total_seconds": (
                    state["load_seconds"] + jobs_total),
                "one_shot_derived_total_seconds": (
                    jobs_total + gpu_jobs_timed
                    * state["load_seconds"]),
                "one_shot_basis": (
                    "derived: each GPU-routed job "
                    "with a published timing (gate "
                    "passed) pays the measured load "
                    "cost once in the one-shot route; "
                    "CPU-routed jobs pay no GPU load "
                    "in either route, and a gate-"
                    "failed job contributes no timing "
                    "at all. Arithmetic from measured "
                    "parts, not a measured one-shot "
                    "run.")}
            state["aggregate"] = agg
            save()
            send({"type": "bye", "aggregate": agg,
                  "load_events": LOAD_EVENTS})
            log("shutdown requested: bye sent, "
                "exiting 0 (jobs served: %d, "
                "load_events=%d)"
                % (jobs_done, LOAD_EVENTS))
            progress(9, 9, "resident-shutdown")
            return 0
        else:
            send({"type": "error",
                  "reason": "unknown request type %r"
                            % (rtype,),
                  "load_events": LOAD_EVENTS})
    # stdin closed without a shutdown request: the
    # parent is gone or closed the pipe. Exit
    # nonzero so the record shows this was NOT a
    # clean shutdown.
    log("stdin EOF without a shutdown request: "
        "exiting 14 (not a clean stop)")
    state["fatal"] = ("stdin closed without a "
                      "shutdown request")
    save()
    return 14


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(13)
'''


# ---------------- the resident handle ----------------
# The resident child is launched ONCE via
# subprocess.Popen -- the one Popen exception in
# this script (a resident process outlives a single
# call by definition; every other child here is a
# bounded subprocess.run utility call). It is
# stopped ONLY through its own handle: graceful
# shutdown request, then terminate(), then kill(),
# each on this handle alone. No process
# enumeration, no kill-by-name, ever.

_EOF = object()


class ResidentDied(Exception):
    pass


class ResidentTimeout(Exception):
    pass


class Resident(object):
    def __init__(self, venv_py, resident_path, out_path):
        self.launch_time = time.time()
        self.proc = subprocess.Popen(
            [str(venv_py), str(resident_path),
             str(TEST_VENV), str(out_path),
             str(RUN_DIR), str(FLAG_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
            errors="replace", bufsize=1)
        self.out_q = queue.Queue()
        self.t_out = threading.Thread(
            target=self._pump_stdout, daemon=True)
        self.t_err = threading.Thread(
            target=self._pump_stderr, daemon=True)
        self.t_out.start()
        self.t_err.start()

    def _pump_stdout(self):
        try:
            for line in self.proc.stdout:
                self.out_q.put(line)
        except Exception:
            pass
        self.out_q.put(_EOF)

    def _pump_stderr(self):
        try:
            for line in self.proc.stderr:
                log("  [resident] %s" % line.rstrip())
        except Exception:
            pass

    def phase_remaining(self):
        return JOB_PHASE_DEADLINE_S - (
            time.time() - self.launch_time)

    def send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def recv(self, what):
        """Read the next protocol message. Bounded
        by the per-response timeout AND the parent
        job-phase deadline, whichever comes first."""
        budget = min(RESPONSE_TIMEOUT_S,
                     self.phase_remaining())
        if budget <= 0:
            raise ResidentTimeout(
                "job-phase deadline (%d s) exhausted "
                "while waiting for %s"
                % (JOB_PHASE_DEADLINE_S, what))
        deadline = time.time() + budget
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise ResidentTimeout(
                    "no %s within %.0f s" % (what, budget))
            try:
                item = self.out_q.get(timeout=left)
            except queue.Empty:
                raise ResidentTimeout(
                    "no %s within %.0f s" % (what, budget))
            if item is _EOF:
                raise ResidentDied(
                    "resident stdout reached EOF while "
                    "waiting for %s (exit code: %s)"
                    % (what, self.proc.poll()))
            line = item.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except Exception:
                log("  [resident] non-protocol stdout "
                    "line ignored: %s" % line[:200])
                continue

    def stop(self, bye_received):
        """Stop the resident through its own handle
        only and prove the exit. Returns the stop
        report recorded in RESULT_JSON."""
        report = {"graceful_bye_received": bool(bye_received),
                  "stop_stage": None,
                  "exit_code": None,
                  "post_exit_probe": None,
                  "stdout_eof_reached": False,
                  "clean_stop_proven": False}
        proc = self.proc
        if proc.poll() is None:
            try:
                proc.wait(timeout=SHUTDOWN_GRACE_S)
                report["stop_stage"] = "graceful"
            except subprocess.TimeoutExpired:
                pass
        elif bye_received:
            # It sent bye and exited on its own
            # before the wait began: that IS the
            # graceful path.
            report["stop_stage"] = "graceful"
        else:
            report["stop_stage"] = (
                "already-exited-before-stop")
        if proc.poll() is None:
            log("  stop: graceful wait expired; "
                "terminate() on the resident handle "
                "(documented escalation)")
            try:
                proc.terminate()
            except Exception as e:
                log("  stop: terminate() raised: %r" % (e,))
            try:
                proc.wait(timeout=TERMINATE_WAIT_S)
                report["stop_stage"] = "terminate"
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            log("  stop: terminate wait expired; "
                "kill() on the resident handle "
                "(documented last resort)")
            try:
                proc.kill()
            except Exception as e:
                log("  stop: kill() raised: %r" % (e,))
            try:
                proc.wait(timeout=KILL_WAIT_S)
                report["stop_stage"] = "kill"
            except subprocess.TimeoutExpired:
                pass
        report["exit_code"] = proc.poll()
        # Final probe: a stopped resident cannot
        # answer. Writing a probe request to its
        # closed stdin must fail, and its stdout
        # reader must have reached EOF.
        try:
            proc.stdin.write(json.dumps(
                {"type": "probe"}) + "\n")
            proc.stdin.flush()
            report["post_exit_probe"] = (
                "write to the resident stdin "
                "SUCCEEDED after exit -- the pipe is "
                "not provably closed")
            probe_unanswered = False
        except (BrokenPipeError, OSError, ValueError) as e:
            report["post_exit_probe"] = (
                "probe write after exit failed as "
                "expected (%s); no answer is possible "
                "from a stopped resident"
                % type(e).__name__)
            probe_unanswered = True
        except Exception as e:
            report["post_exit_probe"] = (
                "probe write after exit raised %r; "
                "treated as unanswered only if the "
                "exit code is recorded" % (e,))
            probe_unanswered = report["exit_code"] is not None
        self.t_out.join(timeout=5)
        report["stdout_eof_reached"] = not self.t_out.is_alive()
        report["clean_stop_proven"] = bool(
            report["graceful_bye_received"]
            and report["stop_stage"] == "graceful"
            and report["exit_code"] == 0
            and probe_unanswered
            and report["stdout_eof_reached"])
        log("  stop report: stage=%s exit=%s clean=%s "
            "(%s)"
            % (report["stop_stage"], report["exit_code"],
               report["clean_stop_proven"],
               report["post_exit_probe"]))
        return report


# ---------------- parent main ----------------

def main():
    global GPU_STATE_START
    log("=== MATH SEAT STAGE 3 (RESIDENT): RX 5700 XT "
        "(gfx1010) -- item E9, off-label ===")
    log("  Question: can ONE resident math-seat "
        "process load the 5700 XT once and serve a "
        "bounded mixed job series (HPS + FFT + Monte "
        "Carlo), honoring the Stage 1 flag switch "
        "per job, gating every job, and stopping "
        "cleanly through its own handle? Verdict "
        "categories are stated in the file header "
        "before any measurement.")
    progress(0, TOTAL_STAGES, "start")

    # ---- stage 1: LM Studio gate (fail-closed) ----
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        verdict = ("WALLED: LM Studio gate: %s: %s"
                   % (lm_status, lm_detail))
        log("ABORT: %s" % verdict)
        emit_result({"item": "E9",
                     "stage": 3,
                     "status": "aborted"
                     if lm_status == "loaded"
                     else "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "gpu_state_start":
                         "unavailable: run aborted at "
                         "the LM Studio gate before "
                         "GPU state sampling",
                     "gpu_state_end":
                         "unavailable: run aborted at "
                         "the LM Studio gate before "
                         "GPU state sampling"})
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress(1, TOTAL_STAGES, "lm-gate-clear")

    # ---- stage 2: flag check BEFORE any GPU work --
    flag_rec = read_flag_state()
    log("  flag check (before any GPU work): "
        "present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"].upper()))
    if flag_rec["state"] == "off":
        log("  seat off: ran on CPU -- live jobs will "
            "take the CPU fallback; the GPU direction "
            "is exercised per-job only as the labeled "
            "simulated opposite (job5)")
    progress(2, TOTAL_STAGES,
             "flag-checked-seat-%s" % flag_rec["state"])

    # ---- stage 3: env header + GPU state start ----
    print_env_header(flag_rec)
    GPU_STATE_START = log_gpu_state("start")
    progress(3, TOTAL_STAGES, "env-header-done")

    venv_py = TEST_VENV / "Scripts" / "python.exe"
    if not venv_py.is_file():
        verdict = ("WALLED: gfx1010 test venv python "
                   "not found at %s -- nothing tested"
                   % venv_py)
        log("RESULT: %s" % verdict)
        gpu_end = log_gpu_state("end")
        emit_result({"item": "E9", "stage": 3,
                     "status": "blocked",
                     "verdict": verdict,
                     "flag_path": str(FLAG_PATH),
                     "flag_as_found": flag_rec,
                     "gpu_state_start": GPU_STATE_START,
                     "gpu_state_end": gpu_end})
        return 0

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    resident_path = RUN_DIR / "math_seat_stage3_resident.py"
    resident_path.write_text(RESIDENT_CODE, encoding="utf-8")
    out_path = RUN_DIR / "math-seat-stage3-results.json"
    log("run dir: %s" % RUN_DIR)
    log("resident (input file): %s (%s bytes)"
        % (resident_path, file_size_or_none(resident_path)))
    log("+ %s %s (ONE resident child, Popen)"
        % (venv_py, resident_path))
    progress(4, TOTAL_STAGES, "resident-launching")

    resident = None
    ready = None
    job_records = []
    probe_rec = None
    bye_rec = None
    stop_report = None
    series_error = None
    try:
        resident = Resident(venv_py, resident_path, out_path)
        msg = resident.recv("ready/fatal message")
        if msg.get("type") == "fatal":
            series_error = ("resident load failed: %s"
                            % msg.get("reason"))
        elif msg.get("type") == "ready":
            ready = msg
            log("  resident ready: load_events=%s "
                "load_seconds=%s device=%s"
                % (ready.get("load_events"),
                   ready.get("load_seconds"),
                   (ready.get("device") or {}).get("name")))
        else:
            series_error = ("unexpected first resident "
                            "message: %s" % (msg,))
    except (ResidentDied, ResidentTimeout) as e:
        series_error = "resident start failed: %s" % (e,)
    except Exception as e:
        series_error = ("resident launch failed: %r" % (e,))

    # ---- stage 5: the fixed job series -----------
    if ready is not None:
        for spec in JOBS:
            job_id = spec["job_id"]
            elements = JOB_ELEMENTS[(spec["kind"],
                                     spec["size"])]
            # Parent per-job flag read (read-only),
            # and the parent's independent routing
            # expectation for this job.
            pflag = read_flag_state()
            live_on = (pflag["state"] == "on")
            eff_on = (not live_on) \
                if spec["flag_mode"] == "simulated" \
                else live_on
            expected_seat = route_for(elements, eff_on)
            log("  job %s: parent flag read -> %s; "
                "mode=%s effective=%s; expected seat %s"
                % (job_id, pflag["state"],
                   spec["flag_mode"],
                   "on" if eff_on else "off",
                   expected_seat))
            try:
                resident.send({"type": "job",
                               "job_id": job_id,
                               "kind": spec["kind"],
                               "size": spec["size"],
                               "flag_mode": spec["flag_mode"]})
                resp = resident.recv("job_result for %s"
                                     % job_id)
            except (ResidentDied, ResidentTimeout) as e:
                series_error = ("job series broken at "
                                "%s: %s" % (job_id, e))
                break
            except Exception as e:
                series_error = ("job %s transport "
                                "failed: %r" % (job_id, e))
                break
            if resp.get("type") == "error":
                series_error = ("resident error at %s: "
                                "%s" % (job_id,
                                        resp.get("reason")))
                job_records.append({
                    "job_id": job_id,
                    "error": resp.get("reason"),
                    "parent_flag_read": pflag,
                    "parent_expected_seat": expected_seat})
                break
            if resp.get("type") != "job_result":
                series_error = ("unexpected response "
                                "at %s: %s" % (job_id, resp))
                break
            resp["parent_flag_read"] = pflag
            resp["parent_expected_seat"] = expected_seat
            resp["parent_flag_state"] = pflag["state"]
            job_records.append(resp)
            log("  job %s done: seat=%s (expected %s) "
                "gate=%s job_seconds=%s load_events=%s"
                % (job_id, resp.get("seat_actually_ran"),
                   expected_seat,
                   (resp.get("gate") or {}).get("pass"),
                   resp.get("job_seconds"),
                   resp.get("load_events")))
            progress(5, TOTAL_STAGES,
                     "job-done-%s" % job_id)

    # ---- stage 6: probe, shutdown, stop proof ----
    if resident is not None:
        if resident.proc.poll() is None \
                and series_error is None:
            try:
                resident.send({"type": "probe"})
                probe_rec = resident.recv("probe pong")
                log("  probe: %s" % (probe_rec,))
            except Exception as e:
                probe_rec = {"type": "probe_failed",
                             "detail": "%r" % (e,)}
                log("  probe FAILED: %r" % (e,))
            try:
                resident.send({"type": "shutdown"})
                bye = resident.recv("shutdown bye")
                if bye.get("type") == "bye":
                    bye_rec = bye
                    log("  shutdown: bye received "
                        "(load_events=%s)"
                        % bye.get("load_events"))
                else:
                    log("  shutdown: unexpected reply: "
                        "%s" % (bye,))
            except Exception as e:
                log("  shutdown reply not received: %r "
                    "-- stop escalates on the handle"
                    % (e,))
        stop_report = resident.stop(bye_rec is not None)
    progress(6, TOTAL_STAGES, "resident-stopped")

    # ---- stage 7: flag stability + GPU end -------
    flag_after = read_flag_state()
    flag_unchanged = bool(
        flag_after["present"] == flag_rec["present"]
        and flag_after.get("content_sha256")
        == flag_rec.get("content_sha256"))
    gpu_end = log_gpu_state("end")
    progress(7, TOTAL_STAGES, "gpu-state-end-done")

    # ---- verdict (mechanical, per the header) ----
    load_counts = []
    if ready is not None:
        load_counts.append(ready.get("load_events"))
    for r in job_records:
        if "load_events" in r:
            load_counts.append(r.get("load_events"))
    if bye_rec is not None:
        load_counts.append(bye_rec.get("load_events"))
    load_once_ok = bool(load_counts) and all(
        c == 1 for c in load_counts)

    jobs_by_id = {r.get("job_id"): r for r in job_records}
    all_jobs_present = all(
        s["job_id"] in jobs_by_id
        and jobs_by_id[s["job_id"]].get("type")
        == "job_result"
        for s in JOBS)
    gate_failures = []
    routing_failures = []
    if all_jobs_present:
        for s in JOBS:
            r = jobs_by_id[s["job_id"]]
            if not (r.get("gate") or {}).get("pass"):
                gate_failures.append(s["job_id"])
            if r.get("seat_actually_ran") \
                    != r.get("mandated_seat"):
                routing_failures.append(
                    "%s ran on %s, resident mandated %s"
                    % (s["job_id"],
                       r.get("seat_actually_ran"),
                       r.get("mandated_seat")))
            if r.get("seat_actually_ran") \
                    != r.get("parent_expected_seat"):
                routing_failures.append(
                    "%s ran on %s, parent expected %s "
                    "from its own per-job flag read"
                    % (s["job_id"],
                       r.get("seat_actually_ran"),
                       r.get("parent_expected_seat")))
    probe_ok = bool(
        probe_rec is not None
        and probe_rec.get("type") == "pong"
        and probe_rec.get("load_events") == 1)
    clean_stop = bool(stop_report
                      and stop_report.get("clean_stop_proven"))

    # Parent-side aggregate, computed from the job
    # records (cross-checked against the resident
    # aggregate in the bye message when present).
    load_seconds = (ready or {}).get("load_seconds")
    sum_job = 0.0
    gpu_jobs = 0
    gpu_jobs_timed = 0
    for r in job_records:
        if r.get("job_seconds") is not None:
            sum_job += r["job_seconds"]
            if r.get("seat_actually_ran") == "gpu":
                gpu_jobs_timed += 1
        if r.get("seat_actually_ran") == "gpu":
            gpu_jobs += 1
    aggregate = None
    if load_seconds is not None and all_jobs_present:
        aggregate = {
            "load_seconds": load_seconds,
            "load_events_observed": load_counts,
            "jobs_served": len(job_records),
            "gpu_jobs": gpu_jobs,
            "gpu_jobs_with_timing": gpu_jobs_timed,
            "sum_job_seconds": sum_job,
            "resident_total_seconds": load_seconds + sum_job,
            "one_shot_derived_total_seconds": (
                sum_job + gpu_jobs_timed * load_seconds),
            "one_shot_basis": (
                "derived by the parent from measured "
                "parts: each GPU-routed job with a "
                "published timing (gate passed) pays "
                "the measured load cost once in the "
                "one-shot route; CPU-routed jobs pay "
                "no GPU load in either route, and a "
                "gate-failed job contributes no "
                "timing at all. NOT a separately "
                "measured one-shot run."),
            "resident_aggregate_from_bye": (
                (bye_rec or {}).get("aggregate")),
            "stage2_context": STAGE2_CONTEXT}

    walled = []
    if series_error:
        walled.append(series_error)
    if ready is None and not series_error:
        walled.append("resident never became ready")
    if not load_once_ok:
        walled.append("load-once proof failed: "
                      "load_events observed %s"
                      % (load_counts,))
    if not all_jobs_present:
        walled.append("job series incomplete: %d of "
                      "%d job results recorded"
                      % (len([r for r in job_records
                              if r.get("type")
                              == "job_result"]),
                         len(JOBS)))
    if gate_failures:
        walled.append("correctness gate failed for: "
                      + ", ".join(gate_failures))
    if routing_failures:
        walled.append("routing violated: "
                      + "; ".join(routing_failures))
    if not probe_ok and not walled:
        walled.append("pre-shutdown probe did not "
                      "answer pong with load_events 1")

    shortfalls = []
    if not walled:
        if not clean_stop:
            shortfalls.append(
                "clean stop not proven (stop report: "
                "%s)" % (stop_report,))
        if not flag_unchanged:
            shortfalls.append(
                "flag file changed during the run "
                "(flag_unchanged_by_run=false), so "
                "the per-job flag evidence is not "
                "stable even though each job recorded "
                "its own read")

    if walled:
        verdict = "WALLED: " + "; ".join(walled)
        status = "blocked"
    elif shortfalls:
        verdict = ("RESIDENT WORKS BUT "
                   + "; ".join(shortfalls)
                   + " -- series complete: %d jobs, "
                     "load_events=1 throughout, all "
                     "gates passed, routing honored "
                     "per job"
                   % len(job_records))
        status = "done"
    else:
        verdict = (
            "RESIDENT PROVEN: one resident process "
            "loaded the 5700 XT exactly once "
            "(load_events=1 in the ready message, "
            "all %d job responses, and the shutdown "
            "reply; load_seconds=%s) and served the "
            "full series (HPS + FFT + Monte Carlo, "
            "big and small), every job passing its "
            "correctness gate, routing honored per "
            "job from per-job flag re-reads (small "
            "jobs on CPU below the %d-element "
            "threshold; job5 on the simulated-"
            "opposite seat; fallback stated wherever "
            "the effective state was off), flag "
            "stable all run "
            "(flag_unchanged_by_run=true), probe "
            "answered before shutdown, and a clean "
            "stop proven through the resident's own "
            "handle (graceful bye, exit code 0, "
            "post-exit probe unanswered). Resident "
            "total %s s vs derived one-shot total "
            "%s s (derived, labeled; see aggregate)"
            % (len(job_records),
               ("%.4f" % load_seconds)
               if load_seconds is not None
               else "unavailable",
               ROUTE_THRESHOLD_ELEMENTS,
               ("%.4f" % aggregate["resident_total_seconds"])
               if aggregate else "unavailable",
               ("%.4f" % aggregate[
                   "one_shot_derived_total_seconds"])
               if aggregate else "unavailable"))
        status = "done"

    log("--- summary ---")
    if ready is not None:
        d = ready.get("device") or {}
        log("device: %s (index %s, arch %s)"
            % (d.get("name"), d.get("index"),
               d.get("arch")))
    log("  flag as found: present=%s, %s -> seat %s"
        % (flag_rec["present"],
           flag_rec["content_summary"],
           flag_rec["state"]))
    log("  flag unchanged by run: %s" % flag_unchanged)
    log("  load_events observed: %s" % (load_counts,))
    for r in job_records:
        log("  %s: seat=%s gate=%s job_seconds=%s "
            "check_seconds=%s"
            % (r.get("job_id"),
               r.get("seat_actually_ran"),
               (r.get("gate") or {}).get("pass"),
               r.get("job_seconds"),
               r.get("check_seconds")))
        if r.get("fallback_statement"):
            log("    %s" % r["fallback_statement"])
    if stop_report:
        log("  stop report: %s" % (stop_report,))
    log("verdict: %s" % verdict)
    log("results (resident mirror): %s" % out_path)

    summary = {"item": "E9", "stage": 3,
               "status": status,
               "verdict": verdict,
               "flag_path": str(FLAG_PATH),
               "flag_as_found": flag_rec,
               "flag_after_run": flag_after,
               "flag_unchanged_by_run": flag_unchanged,
               "flag_content_sha256_before":
                   flag_rec.get("content_sha256"),
               "flag_content_sha256_after":
                   flag_after.get("content_sha256"),
               "route_threshold_elements":
                   ROUTE_THRESHOLD_ELEMENTS,
               "job_series": JOBS,
               "ready": ready,
               "jobs": job_records,
               "probe": probe_rec,
               "bye": bye_rec,
               "stop_report": stop_report,
               "load_once_ok": load_once_ok,
               "aggregate": aggregate,
               "series_error": series_error,
               "job_id": RUN_DIR.name,
               "date": time.strftime("%Y-%m-%d"),
               "run_dir": str(RUN_DIR),
               "results_file": str(out_path),
               "resident_file": str(resident_path),
               "gpu_state_start": GPU_STATE_START,
               "gpu_state_end": gpu_end,
               "ship": None,
               "catalog_entry": None,
               "catalog_candidate": None}
    if ready is not None:
        summary["device"] = ready.get("device")
    emit_result(summary)
    progress(8, TOTAL_STAGES, "done")
    log("=== MATH SEAT STAGE 3 DONE (status=%s) ==="
        % status)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "E9", "stage": 3,
                "status": "blocked",
                "verdict": ("WALLED: parent crashed "
                            "before completion; see "
                            "traceback above"),
                "flag_path": str(FLAG_PATH),
                "gpu_state_start": GPU_STATE_START
                    or ("unavailable: parent crashed "
                        "before the start GPU "
                        "clock/power state could be "
                        "sampled"),
                "gpu_state_end":
                    "unavailable: parent crashed "
                    "before end-of-run GPU state "
                    "sampling"})
        except Exception:
            pass
        sys.exit(13)
