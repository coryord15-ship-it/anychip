# READY
"""Deploy Joe Link agent v1.4-linux on this box.

Submitted as a job to the CURRENT (v1.2) agent. Installs the embedded v1.4
agent source over ~/joe-link/joe-link-linux.py (after backing up the live
file), then schedules the agent's systemd user service to restart 10 s
AFTER this job exits, via a detached systemd-run timer — the restart is
never run synchronously from inside the job.

Aborts (DEPLOY_ABORTED, exit 1) BEFORE touching the live file if the
systemd user service cannot be identified, the payload fails its size /
sha256 checks, or the decoded source fails py_compile.
"""
import base64
import hashlib
import os
import platform
import py_compile
import shutil
import subprocess
import sys
from datetime import datetime

EXPECTED_SIZE = 25668
EXPECTED_SHA256 = "6f4cf2be54ec5ea04975c3c1cd756a9a99c0a1ba7080026835f97c38f8d5d404"
PAYLOAD_B64 = "TRAINING_PAYLOAD payloads/f3a09797ff84e81b.b64.txt"

LIVE = os.path.expanduser("~/joe-link/joe-link-linux.py")
TMP = os.path.expanduser("~/joe-link/.joe-link-linux.py.v14.tmp")
TOTAL = 5


def progress(done, value):
    print(f"PROGRESS label=deployv14 done={done} total={TOTAL} value={value}", flush=True)


def abort(reason):
    print(f"DEPLOY_ABORTED reason={reason}", flush=True)
    sys.exit(1)


def find_unit():
    """Return the joe-link systemd user service name, or None."""
    try:
        out = subprocess.run(
            ["systemctl", "--user", "list-units", "--type=service", "--all",
             "--no-legend", "--no-pager"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception as e:
        print(f"systemctl list-units failed: {e}", flush=True)
        return None
    names = []
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        tok = parts[0].lstrip("●").strip()
        if tok.endswith(".service") and "joe-link" in tok:
            names.append(tok)
    if "joe-link.service" in names:
        return "joe-link.service"
    return names[0] if names else None


def main():
    print(f"host={platform.node()} date={datetime.now().isoformat()} "
          f"python={sys.version.split()[0]}", flush=True)
    progress(0, "starting")

    # Phase 1: identify the agent's systemd user service FIRST. If it cannot
    # be identified, abort before installing anything so state stays clean.
    unit = find_unit()
    if not unit:
        abort("no-service-found")
    print(f"service unit: {unit}", flush=True)
    if not os.path.isfile(LIVE):
        abort("no-live-agent-file")
    progress(1, "service-found")

    # Phase 2: decode the payload and verify it byte-for-byte before use.
    try:
        raw = base64.b64decode(PAYLOAD_B64)
    except Exception as e:
        abort(f"payload-decode-failed: {e}")
    if len(raw) != EXPECTED_SIZE:
        abort(f"payload-size-mismatch got={len(raw)} want={EXPECTED_SIZE}")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        abort(f"payload-hash-mismatch got={digest}")
    print(f"payload verified: {len(raw)} bytes sha256={digest}", flush=True)
    progress(2, "payload-verified")

    # Phase 3: back up the live agent file (still v1.2 — v1.3 never deployed).
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = f"{LIVE}.bak-v12-{stamp}"
    shutil.copy2(LIVE, backup)
    print(f"backup written: {backup}", flush=True)
    progress(3, "backup-done")

    # Phase 4: write v1.4 to a temp file in the same dir, compile-check and
    # size-check it, and only then move it into place.
    try:
        with open(TMP, "wb") as f:
            f.write(raw)
        py_compile.compile(TMP, cfile=TMP + "c", doraise=True)
        if os.path.getsize(TMP) != EXPECTED_SIZE:
            abort(f"temp-size-mismatch got={os.path.getsize(TMP)} want={EXPECTED_SIZE}")
    except SystemExit:
        raise
    except Exception as e:
        try:
            os.unlink(TMP)
        except Exception:
            pass
        abort(f"temp-verify-failed: {e}")
    try:
        os.unlink(TMP + "c")
    except Exception:
        pass
    os.replace(TMP, LIVE)
    print(f"installed: {LIVE} ({os.path.getsize(LIVE)} bytes)", flush=True)
    progress(4, "installed")

    # Phase 5: schedule the restart for AFTER this job exits. systemd-run
    # hands the timer to the user manager, detached from this job's process
    # group, so the agent's job-kill logic cannot take it down.
    r = subprocess.run(
        ["systemd-run", "--user", "--on-active=10s", "--collect",
         "/usr/bin/systemctl", "--user", "restart", unit],
        capture_output=True, text=True, timeout=30)
    print((r.stdout or "") + (r.stderr or ""), flush=True)
    if r.returncode != 0:
        print(f"DEPLOY_INSTALLED_BUT_RESTART_NOT_SCHEDULED rc={r.returncode} "
              f"unit={unit} (v1.4 file is in place; restart {unit} manually)",
              flush=True)
        sys.exit(1)
    progress(5, "restart-scheduled")
    print("DEPLOY_INSTALLED restart scheduled", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
