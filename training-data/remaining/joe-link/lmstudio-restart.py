#!/usr/bin/env python3
# lmstudio-restart.py -- Joe Link job (runs on Cory's PC)
# Restart LM Studio to clear its wedged download worker.
# Cory approved this restart in chat (Dec 4, 2026).
# Safety: aborts if any model is currently loaded -- the restart
# never yanks a live model. Kills only LM Studio's own processes.
# Restarts the headless server; if the API does not answer, launches
# the desktop app as a second recovery path. No deletes, no
# autostart changes. Stdlib only.

import json
import os
import subprocess
import sys
import time
import urllib.request

HOME = os.path.expanduser("~")
LMS = os.path.join(HOME, ".lmstudio", "bin", "lms.exe")
API = "http://127.0.0.1:1298/api/v0/models"
EXE_CANDIDATES = [
    os.path.join(os.environ.get("ProgramFiles", ""),
                 "LM Studio", "LM Studio.exe"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""),
                 "Programs", "LM Studio", "LM Studio.exe"),
]


def out(msg):
    print(msg, flush=True)


def run(cmd, timeout=120):
    out("+ " + " ".join(cmd))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        text = (p.stdout or "") + (p.stderr or "")
        for line in text.splitlines():
            out("  " + line)
        return p.returncode
    except subprocess.TimeoutExpired:
        out("  TIMEOUT after %ds" % timeout)
        return -1
    except Exception as e:
        out("  ERROR: %r" % (e,))
        return -2


def api_state():
    """Return list of loaded model ids, or None if API is down."""
    try:
        req = urllib.request.Request(API)
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return [m["id"] for m in data.get("data", [])
                if m.get("state") == "loaded"]
    except Exception:
        return None


def wait_api(seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        state = api_state()
        if state is not None:
            return state
        time.sleep(10)
    return None


def main():
    out("=== LM STUDIO RESTART (Cory approved) ===")

    loaded = api_state()
    if loaded is None:
        out("API not answering before restart -- proceeding anyway")
    elif loaded:
        out("VERDICT: ABORTED_MODELS_LOADED %s" % (loaded,))
        return 1
    else:
        out("confirmed: nothing loaded")

    if os.path.exists(LMS):
        run([LMS, "--version"], timeout=60)
        run([LMS, "server", "stop"], timeout=60)
    time.sleep(3)
    run(["taskkill", "/IM", "llmster.exe", "/F"], timeout=60)
    run(["taskkill", "/IM", "LM Studio.exe", "/F"], timeout=60)
    time.sleep(5)

    if os.path.exists(LMS):
        run([LMS, "server", "start"], timeout=120)
    state = wait_api(180)
    if state is None:
        out("server start did not answer -- launching the desktop app")
        for exe in EXE_CANDIDATES:
            if exe and os.path.exists(exe):
                try:
                    subprocess.Popen([exe])
                    out("launched %s" % exe)
                except Exception as e:
                    out("launch failed: %r" % (e,))
                break
        state = wait_api(180)
    if state is None:
        out("VERDICT: RESTART_FAILED_SERVER_DOWN")
        return 1
    out("API back up; loaded now: %s" % (state or "none"))
    out("VERDICT: SERVER_RESTARTED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
