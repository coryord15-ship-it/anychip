# stack-harvest: nudge a stalled Dropbox sync for the stack edit finals.
# Starts Dropbox if needed, then copies the two finished files to fresh
# names in the same job folder (new files re-enter the sync queue).
import os, shutil, subprocess, sys, time

SRC_DIR = r"D:\Dropbox\Dropbox\joe-link\jobs\20261205-133502-stack-edit-pc"
FILES = [
    ("stack-saturday-edit-pc.mp4", 0),
    ("stack-saturday-edit-pc-lite.mp4", 0),
]
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harvest-status.txt")
t0 = time.time()

def log(msg):
    line = "[%6.1f s] %s" % (time.time() - t0, msg)
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except OSError:
        pass

def main():
    log("=== STACK HARVEST ===")
    # Is Dropbox running? If not, start it (it does not autostart).
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Dropbox.exe"],
                         capture_output=True, text=True, errors="replace").stdout
    if "Dropbox.exe" in out:
        log("Dropbox already running")
    else:
        exe = r"C:\Program Files (x86)\Dropbox\Client\Dropbox.exe"
        if not os.path.isfile(exe):
            exe = r"C:\Program Files\Dropbox\Client\Dropbox.exe"
        if os.path.isfile(exe):
            subprocess.Popen([exe])
            log("Dropbox started: " + exe)
        else:
            log("Dropbox.exe not found in either Program Files path")
    for name, _ in FILES:
        src = os.path.join(SRC_DIR, name)
        if not os.path.isfile(src):
            log("MISSING on PC: " + name)
            continue
        size = os.path.getsize(src)
        dst = os.path.join(SRC_DIR, name.replace(".mp4", "-up.mp4"))
        if os.path.isfile(dst) and os.path.getsize(dst) == size:
            log("copy already present: %s (%d bytes)" % (os.path.basename(dst), size))
            continue
        shutil.copyfile(src, dst)
        ok = os.path.getsize(dst) == size
        log("copied %s -> %s (%d bytes, size match: %s)" % (name, os.path.basename(dst), size, ok))
    log("=== HARVEST DONE ===")

try:
    main()
except Exception as e:
    log("FATAL: %r" % (e,))
    sys.exit(1)
