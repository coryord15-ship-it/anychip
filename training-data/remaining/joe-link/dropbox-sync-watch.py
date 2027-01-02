# dropbox-sync-watch: Dropbox is not running on the PC, so the
# new Joe Link agent (v1.5) uploaded to Dropbox never synced
# down. Start Dropbox (only if not running -- the dropbox-kick
# pattern, no kills), then poll the agent file until the new
# version lands on disk.
import os
import re
import subprocess
import time

START = time.time()
job_dir = os.getcwd()
agent_dir = os.path.dirname(os.path.dirname(job_dir))
TARGET = os.path.join(agent_dir, "joe-link.py")
CANDIDATES = [
    r"C:\Program Files (x86)\Dropbox\Client\Dropbox.exe",
    r"C:\Program Files\Dropbox\Client\Dropbox.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Dropbox\bin\Dropbox.exe"),
]
WAIT_S = 240


def log(msg):
    print(msg, flush=True)


def dropbox_running():
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Dropbox.exe", "/NH"],
            capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace")
        return "Dropbox.exe" in (out.stdout or "")
    except Exception as e:
        log("tasklist error: %s" % e)
        return False


def disk_version():
    try:
        with open(TARGET, encoding="utf-8", errors="replace") as f:
            head = f.read(200000)
        m = re.search(r'VERSION\s*=\s*"([^"]+)"', head)
        return m.group(1) if m else None
    except OSError:
        return None


log("=== DROPBOX SYNC WATCH ===")
log("target: %s (disk VERSION now: %s)" % (TARGET, disk_version()))
if not dropbox_running():
    exe = next((c for c in CANDIDATES if os.path.isfile(c)), None)
    if exe is None:
        log("FAIL: Dropbox.exe not found in candidate paths")
        raise SystemExit(1)
    log("starting: %s" % exe)
    subprocess.Popen([exe], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)
else:
    log("dropbox already running")

deadline = START + WAIT_S
while time.time() < deadline:
    v = disk_version()
    elapsed = int(time.time() - START)
    print("PROGRESS label=sync done=%d total=%d value=v%s"
          % (elapsed, WAIT_S, v), flush=True)
    if v == "1.5":
        log("SYNCED: disk joe-link.py is now v1.5 (%d bytes)"
            % os.path.getsize(TARGET))
        log("=== DONE in %.1f s ===" % (time.time() - START))
        raise SystemExit(0)
    time.sleep(10)

log("FAIL: still VERSION %s after %d s" % (disk_version(), WAIT_S))
raise SystemExit(1)
