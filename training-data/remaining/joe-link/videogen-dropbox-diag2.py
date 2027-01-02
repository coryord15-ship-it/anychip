#!/usr/bin/env python3
# videogen-dropbox-diag2.py -- diagnostic job: why did the HOLD MUSIC fixup2
# job (20261201-084451) see no panel PNGs during its 900 s staging window?
# Read-only except for starting Dropbox.exe if it is not running (the same
# action earlier videogen jobs already performed on this PC). Reports:
# Dropbox process state, the target job folder's on-PC contents with sizes,
# and polls up to 600 s for the 18 PNGs to reach their exact sizes.
# Touches nothing else: no installs, no autostart changes, no deletes.

import os
import subprocess
import sys
import time

TARGET_FOLDER_NAME = "20261201-084451-videogen-holdmusic-fixup2"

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

MP4_SIZES = {
    "holdmusic-panel-01.mp4": 979912,
    "holdmusic-panel-02.mp4": 518134,
    "holdmusic-panel-03.mp4": 847810,
    "holdmusic-panel-04.mp4": 782858,
    "holdmusic-panel-05.mp4": 624457,
    "holdmusic-panel-06.mp4": 1167333,
    "holdmusic-panel-08.mp4": 2233130,
    "holdmusic-panel-09.mp4": 1535541,
    "holdmusic-panel-10.mp4": 1002361,
    "holdmusic-panel-11.mp4": 1104866,
    "holdmusic-panel-12.mp4": 1110106,
    "holdmusic-panel-13.mp4": 1983994,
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


def count_at_size(folder, table):
    n = 0
    for name, size in table.items():
        p = os.path.join(folder, name)
        try:
            if os.path.getsize(p) == size:
                n += 1
        except OSError:
            pass
    return n


def list_folder(folder):
    try:
        names = sorted(os.listdir(folder))
    except OSError as e:
        log("listdir failed: %r" % (e,))
        return
    log("folder listing (%d entries):" % len(names))
    for name in names:
        p = os.path.join(folder, name)
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        log("  %s  %d" % (name, sz))


def main():
    here = os.getcwd()
    target = os.path.join(os.path.dirname(here), TARGET_FOLDER_NAME)
    log("diag job started; own folder: %s" % here)
    log("target folder: %s (exists: %s)" % (target, os.path.isdir(target)))
    if os.path.isdir(target):
        list_folder(target)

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
    last = (-1, -1)
    while time.time() < deadline:
        npng = count_at_size(target, PANEL_SIZES)
        nmp4 = count_at_size(target, MP4_SIZES)
        if (npng, nmp4) != last:
            log("at exact size: PNGs %d/18, MP4s %d/12" % (npng, nmp4))
            last = (npng, nmp4)
        if npng == 18:
            log("all 18 panels synced at exact sizes -- done")
            return 0
        time.sleep(15)
    log("timeout: PNGs %d/18, MP4s %d/12 at exact size" % last)
    if os.path.isdir(target):
        list_folder(target)
    return 1


if __name__ == "__main__":
    sys.exit(main())
