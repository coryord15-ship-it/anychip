#!/usr/bin/env python3
# qwen4-lmstudio-prep.py -- Joe Link job (runs on Cory's PC)
# Phase 1 of the Qwen4 install: recon + LM Studio update.
#   - prints lms CLI version and LM Studio app version
#   - prints free space on the models drive and the models dir size
#   - checks winget for an LM Studio update; if one exists:
#       stops LM Studio, upgrades it, restarts the server,
#       waits until the local API answers again
#   - if no update exists, changes nothing
# Read-mostly: the only state change is the app upgrade Cory asked for.
# No autostart changes. No deletes. Stdlib only.

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

HOME = os.path.expanduser("~")
LMS = os.path.join(HOME, ".lmstudio", "bin", "lms.exe")
MODELS_DIR = os.path.join(HOME, ".lmstudio", "models")
API = "http://127.0.0.1:1298/api/v0/models"


def out(msg):
    print(msg, flush=True)


def run(cmd, timeout=120):
    """Run a command, echo its output, return (rc, combined_output)."""
    out("+ " + " ".join(cmd))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        text = (p.stdout or "") + (p.stderr or "")
        for line in text.splitlines():
            out("  " + line)
        return p.returncode, text
    except subprocess.TimeoutExpired:
        out("  TIMEOUT after %ds" % timeout)
        return -1, ""
    except Exception as e:
        out("  ERROR: %r" % (e,))
        return -2, ""


def api_up():
    try:
        req = urllib.request.Request(API)
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return len(data.get("data", []))
    except Exception:
        return None


def dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def main():
    out("=== QWEN4 PREP: recon + LM Studio update ===")

    # --- versions ---
    if os.path.exists(LMS):
        run([LMS, "--version"], timeout=60)
    else:
        out("lms.exe NOT FOUND at %s" % LMS)

    exe_candidates = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""),
                     "Programs", "LM Studio", "LM Studio.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""),
                     "LM Studio", "LM Studio.exe"),
    ]
    for exe in exe_candidates:
        if exe and os.path.exists(exe):
            ps = ("(Get-Item '%s').VersionInfo.ProductVersion"
                  % exe.replace("'", "''"))
            run(["powershell", "-NoProfile", "-Command", ps], timeout=60)
            out("app exe: %s" % exe)
            break
    else:
        out("LM Studio.exe not found in the usual install paths")

    # --- disk space ---
    drive = os.path.splitdrive(MODELS_DIR)[0] + "\\"
    try:
        usage = shutil.disk_usage(drive)
        out("models drive %s free: %.1f GB of %.1f GB"
            % (drive, usage.free / 1e9, usage.total / 1e9))
    except Exception as e:
        out("disk_usage failed: %r" % (e,))
    if os.path.isdir(MODELS_DIR):
        out("models dir %s current size: %.1f GB"
            % (MODELS_DIR, dir_size(MODELS_DIR) / 1e9))
    else:
        out("models dir missing: %s" % MODELS_DIR)

    n = api_up()
    out("LM Studio API: %s" % ("up, %d models" % n if n is not None
                               else "NOT ANSWERING"))

    # --- update check ---
    winget = shutil.which("winget")
    if not winget:
        out("VERDICT: recon done; winget not on PATH, update check skipped")
        return 0
    rc, text = run([winget, "upgrade", "--id", "LMStudio.LMStudio",
                    "--exact", "--accept-source-agreements"], timeout=300)
    low = text.lower()
    no_upgrade_phrases = [
        "no available upgrade",
        "no newer package versions are available",
        "no installed package",
        "no package found",
    ]
    # An upgrade exists only if winget printed a results table with an
    # "Available" column AND a data row for LMStudio carrying a version
    # in that column. Prose matching alone false-positives.
    update_available = False
    if rc == 0 and not any(p in low for p in no_upgrade_phrases):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if "Available" in line and "Version" in line:
                for row in lines[i + 1:]:
                    if "LMStudio" in row:
                        parts = row.split()
                        # Name Id Version Available Source -> >= 4 tokens
                        # after the name means an Available version exists.
                        if len(parts) >= 4:
                            update_available = True
                break
    if not update_available:
        out("VERDICT: LM Studio is current (no winget upgrade offered)")
        return 0

    out("LM Studio update available -- upgrading (Cory asked for this)")
    # Stop LM Studio so the installer can replace files.
    run(["taskkill", "/IM", "LM Studio.exe", "/F"], timeout=60)
    run(["taskkill", "/IM", "llmster.exe", "/F"], timeout=60)
    time.sleep(5)
    upgrade_rc, _ = run([winget, "upgrade", "--id", "LMStudio.LMStudio",
                         "--exact",
                         "--accept-package-agreements",
                         "--accept-source-agreements",
                         "--silent"], timeout=1200)
    if upgrade_rc != 0:
        out("winget upgrade returned rc=%d" % upgrade_rc)

    # Restart the headless server no matter how the upgrade went.
    if os.path.exists(LMS):
        run([LMS, "server", "start"], timeout=120)
    deadline = time.time() + 180
    back = False
    while time.time() < deadline:
        n = api_up()
        if n is not None:
            out("LM Studio API back up, %d models" % n)
            back = True
            break
        time.sleep(10)
    if not back:
        # Second recovery attempt: launch the desktop app itself, which
        # brings its server up with it, then poll again.
        out("server start did not answer -- trying the desktop app")
        for exe in exe_candidates:
            if exe and os.path.exists(exe):
                try:
                    subprocess.Popen([exe])
                    out("launched %s" % exe)
                except Exception as e:
                    out("launch failed: %r" % (e,))
                break
        deadline = time.time() + 180
        while time.time() < deadline:
            n = api_up()
            if n is not None:
                out("LM Studio API back up via app, %d models" % n)
                back = True
                break
            time.sleep(10)
    if not back:
        out("VERDICT: UPGRADED_BUT_SERVER_DOWN -- API did not return")
        return 1

    if os.path.exists(LMS):
        run([LMS, "--version"], timeout=60)
    if upgrade_rc != 0:
        out("VERDICT: upgrade attempted (rc=%d); server answering again, "
            "but the upgrade itself did not complete cleanly" % upgrade_rc)
        return 1
    out("VERDICT: LM Studio updated and server answering again")
    return 0


if __name__ == "__main__":
    sys.exit(main())
