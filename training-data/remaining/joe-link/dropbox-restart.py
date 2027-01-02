# dropbox-restart: bounce the Dropbox client on Cory's PC to clear a
# stalled upload queue, then confirm it is running again.
import os, subprocess, sys, time

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dropbox-restart-status.txt")
t0 = time.time()

def log(msg):
    line = "[%6.1f s] %s" % (time.time() - t0, msg)
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except OSError:
        pass

def running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Dropbox.exe"],
                         capture_output=True, text=True, errors="replace").stdout
    return "Dropbox.exe" in out

def main():
    log("=== DROPBOX RESTART ===")
    log("running before: %s" % running())
    subprocess.run(["taskkill", "/IM", "Dropbox.exe", "/F"],
                   capture_output=True, text=True, errors="replace")
    for i in range(10):
        if not running():
            break
        time.sleep(2)
    log("running after kill: %s" % running())
    exe = r"C:\Program Files (x86)\Dropbox\Client\Dropbox.exe"
    if not os.path.isfile(exe):
        exe = r"C:\Program Files\Dropbox\Client\Dropbox.exe"
    if not os.path.isfile(exe):
        log("FATAL: Dropbox.exe not found")
        sys.exit(1)
    subprocess.Popen([exe])
    log("relaunched: " + exe)
    for i in range(15):
        if running():
            break
        time.sleep(2)
    log("running after relaunch: %s" % running())
    log("=== DONE ===")

try:
    main()
except Exception as e:
    log("FATAL: %r" % (e,))
    sys.exit(1)
