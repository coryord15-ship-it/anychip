# dropbox-kick-1.py -- make sure Dropbox is running on the PC so the
# rehearsal clip syncs up, then confirm the clip exists locally.
# Starts Dropbox.exe ONLY if no Dropbox process is running. No kills,
# no deletes, no config changes. Prints the clip's local size.
import os
import subprocess
import time

START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.dirname(HERE)
CLIP = None
try:
    for name in sorted(os.listdir(JOBS)):
        cand = os.path.join(JOBS, name, "rehearsal2-output.mp4")
        if os.path.isfile(cand):
            CLIP = cand
            break
except Exception as e:
    print("clip scan error: %s" % e, flush=True)
if CLIP is None:
    CLIP = os.path.join(HERE, "rehearsal2-output.mp4")
CANDIDATES = [
    r"C:\Program Files (x86)\Dropbox\Client\Dropbox.exe",
    r"C:\Program Files\Dropbox\Client\Dropbox.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Dropbox\bin\Dropbox.exe"),
]


def log(msg):
    print(msg, flush=True)


log("=== DROPBOX KICK ===")
log("clip local path: %s" % CLIP)
if os.path.isfile(CLIP):
    log("clip exists locally: %d bytes" % os.path.getsize(CLIP))
else:
    log("WARNING: clip not found locally")

# Is Dropbox already running?
running = False
try:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Dropbox.exe", "/NH"],
                         capture_output=True, text=True, timeout=60,
                         encoding="utf-8", errors="replace")
    running = "Dropbox.exe" in (out.stdout or "")
except Exception as e:
    log("tasklist error: %s" % e)
log("dropbox running before: %s" % running)

if not running:
    exe = None
    for c in CANDIDATES:
        if os.path.isfile(c):
            exe = c
            break
    if exe is None:
        log("FAIL: Dropbox.exe not found in candidate paths")
        raise SystemExit(1)
    log("starting: %s" % exe)
    subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log("waiting 90 s for Dropbox to start and pick up the file ...")
    time.sleep(90)
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Dropbox.exe", "/NH"],
                             capture_output=True, text=True, timeout=60,
                             encoding="utf-8", errors="replace")
        log("dropbox running after: %s" % ("Dropbox.exe" in (out.stdout or "")))
    except Exception as e:
        log("tasklist error: %s" % e)
else:
    log("already running; giving sync 30 s ...")
    time.sleep(30)

if os.path.isfile(CLIP):
    log("clip still local: %d bytes" % os.path.getsize(CLIP))
log("=== KICK DONE in %.1f s ===" % (time.time() - START))
