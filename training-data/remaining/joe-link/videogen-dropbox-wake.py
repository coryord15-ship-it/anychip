#!/usr/bin/env python3
# videogen-dropbox-wake.py -- recovery job: make sure Dropbox is running on
# the PC and that the HOLD MUSIC batch job's 18 panel PNGs have synced DOWN
# into the batch job folder at their exact sizes. Exits 0 when all 18 are
# present at size, 1 on timeout. Touches nothing else: no installs, no
# autostart changes, no deletes. Starting Dropbox.exe is the same action
# earlier videogen jobs already performed on this PC.

import os
import subprocess
import sys
import time

BATCH_FOLDER_NAME = "20261201-022325-videogen-holdmusic-batch"

PANEL_SIZES = {
    "panel-01.png": 2555101,
    "panel-02.png": 1902452,
    "panel-03.png": 2909704,
    "panel-04.png": 2105283,
    "panel-05.png": 1821169,
    "panel-06.png": 2658621,
    "panel-07.png": 2543916,
    "panel-08.png": 2943163,
    "panel-09.png": 2651395,
    "panel-10.png": 2167058,
    "panel-11.png": 2552844,
    "panel-12.png": 2959177,
    "panel-13.png": 2928196,
    "panel-14.png": 1781338,
    "panel-15.png": 2004462,
    "panel-16.png": 3229423,
    "panel-17.png": 3234524,
    "panel-18.png": 2539241,
}

DROPBOX_CANDIDATES = [
    os.path.expandvars(r"%LOCALAPPDATA%\Dropbox\Client\Dropbox.exe"),
    r"C:\Program Files (x86)\Dropbox\Client\Dropbox.exe",
    r"C:\Program Files\Dropbox\Client\Dropbox.exe",
]

T0 = time.time()


def log(msg):
    print("[%7.1f s] %s" % (time.time() - T0, msg), flush=True)


def dropbox_running():
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Dropbox.exe"],
            capture_output=True, text=True, timeout=30).stdout
        return "Dropbox.exe" in out
    except Exception as e:
        log("tasklist check failed: %r" % (e,))
        return False


def count_at_size(folder):
    n = 0
    for name, size in PANEL_SIZES.items():
        p = os.path.join(folder, name)
        try:
            if os.path.getsize(p) == size:
                n += 1
        except OSError:
            pass
    return n


def main():
    here = os.getcwd()
    batch = os.path.join(os.path.dirname(here), BATCH_FOLDER_NAME)
    log("wake job started; own folder: %s" % here)
    log("batch folder: %s (exists: %s)" % (batch, os.path.isdir(batch)))

    if dropbox_running():
        log("Dropbox.exe already running")
    else:
        started = False
        for cand in DROPBOX_CANDIDATES:
            if os.path.exists(cand):
                try:
                    subprocess.Popen([cand])
                    log("started Dropbox: %s" % cand)
                    started = True
                    break
                except Exception as e:
                    log("failed to start %s: %r" % (cand, e))
        if not started:
            log("Dropbox.exe not running and no candidate path exists")

    deadline = T0 + 600
    last = -1
    while time.time() < deadline:
        n = count_at_size(batch)
        if n != last:
            log("panels at exact size in batch folder: %d/18" % n)
            last = n
        if n == 18:
            log("all 18 panels synced at exact sizes -- done")
            return 0
        time.sleep(15)
    log("timeout: only %d/18 panels at exact size" % last)
    return 1


if __name__ == "__main__":
    sys.exit(main())
