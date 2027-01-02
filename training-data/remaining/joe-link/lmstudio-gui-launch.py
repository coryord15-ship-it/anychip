#!/usr/bin/env python3
# lmstudio-gui-launch.py -- Joe Link job (runs on Cory's PC)
# Relaunch the LM Studio desktop app so its API server is reachable
# the way it was earlier tonight (the headless `lms server start`
# only binds localhost; the app's server answers on the tailnet).
# Aborts if a model is loaded. No kills, no deletes. Stdlib only.

import json
import os
import subprocess
import sys
import time
import urllib.request

HOME = os.path.expanduser("~")
API = "http://127.0.0.1:1298/api/v0/models"
EXE_CANDIDATES = [
    os.path.join(os.environ.get("ProgramFiles", ""),
                 "LM Studio", "LM Studio.exe"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""),
                 "Programs", "LM Studio", "LM Studio.exe"),
]


def out(msg):
    print(msg, flush=True)


def loaded_models():
    try:
        with urllib.request.urlopen(API, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return [m["id"] for m in data.get("data", [])
                if m.get("state") == "loaded"]
    except Exception:
        return None


def main():
    out("=== LM STUDIO GUI LAUNCH ===")
    loaded = loaded_models()
    if loaded:
        out("VERDICT: ABORTED_MODELS_LOADED %s" % (loaded,))
        return 1
    out("nothing loaded (or API down): %s" % (loaded,))

    exe = None
    for cand in EXE_CANDIDATES:
        if cand and os.path.exists(cand):
            exe = cand
            break
    if not exe:
        out("VERDICT: GUI_EXE_NOT_FOUND")
        return 1
    try:
        subprocess.Popen([exe])
        out("launched %s" % exe)
    except Exception as e:
        out("VERDICT: LAUNCH_FAILED %r" % (e,))
        return 1

    deadline = time.time() + 180
    while time.time() < deadline:
        state = loaded_models()
        if state is not None:
            out("API answering on localhost; loaded: %s"
                % (state or "none"))
            out("VERDICT: GUI_UP")
            return 0
        time.sleep(10)
    out("VERDICT: GUI_LAUNCHED_BUT_API_DOWN")
    return 1


if __name__ == "__main__":
    sys.exit(main())
