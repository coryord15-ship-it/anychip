# agent-restart-v17: restart the Joe Link agent so the v1.7
# file already synced to disk goes live. Cory's order, Dec 9
# 2026: "set a script that closes it waits then reopens it."
#
# Shape: this job does almost nothing itself -- it verifies
# the disk file is v1.7 (fail-closed), writes a detached
# helper, launches it, and exits. The HELPER (which survives
# the agent's death because it is spawned detached, in its
# own process group, with no inherited handles) waits for
# this job's done-state to be written, kills the agent
# process by exact PID (identity verified by command line),
# waits for port 8799 to go quiet, relaunches
# RUN-JOE-LINK.bat the same way Cory's double-click does,
# and verifies the new agent answers with version 1.7 and a
# live /watch route. The helper logs its result to
# restart-v17-result.txt in the agent folder.
import os
import re
import subprocess
import sys

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
AGENT_PY = os.path.join(AGENT_DIR, "joe-link.py")
BAT = os.path.join(AGENT_DIR, "RUN-JOE-LINK.bat")
RESULT = os.path.join(AGENT_DIR, "restart-v17-result.txt")
HELPER = os.path.join(JOB_DIR, "restart_helper.py")

HELPER_CODE = r'''
import os
import socket
import subprocess
import sys
import time
import urllib.request

# This helper file lives in <agent>/jobs/<job id>/, so the
# agent folder is three levels up from the file itself.
AGENT_DIR = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RESULT = os.path.join(AGENT_DIR, "restart-v17-result.txt")
BAT = os.path.join(AGENT_DIR, "RUN-JOE-LINK.bat")
PORT = 8799
T0 = time.time()


def log(msg):
    line = "[%5.1f s] %s" % (time.time() - T0, msg)
    try:
        with open(RESULT, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def agent_pids():
    """PIDs whose command line proves they are the agent:
    a python/py process running joe-link.py. Identity is
    verified from the command line, never assumed."""
    ps = ("Get-CimInstance Win32_Process | "
          "Where-Object { $_.CommandLine -and "
          "$_.CommandLine -like '*joe-link.py*' -and "
          "$_.Name -match '^(python|py|pythonw)\\.exe$' } | "
          "ForEach-Object { $_.ProcessId }")
    try:
        r = subprocess.run(["powershell", "-NoProfile",
                            "-Command", ps],
                           capture_output=True, text=True,
                           timeout=30)
        out = []
        for tok in (r.stdout or "").split():
            if tok.isdigit():
                out.append(int(tok))
        return out
    except Exception as e:
        log("agent_pids error: %r" % (e,))
        return []


def port_answering():
    s = socket.socket()
    s.settimeout(2)
    try:
        return s.connect_ex(("127.0.0.1", PORT)) == 0
    finally:
        s.close()


def status_version():
    op = urllib.request.build_opener(
        urllib.request.ProxyHandler({}))
    try:
        with op.open("http://127.0.0.1:%d/status" % PORT,
                     timeout=5) as r:
            import json
            return json.loads(
                r.read().decode("utf-8", "replace")).get(
                "version")
    except Exception:
        return None


def watch_ok():
    op = urllib.request.build_opener(
        urllib.request.ProxyHandler({}))
    try:
        with op.open("http://127.0.0.1:%d/watch" % PORT,
                     timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    log("=== AGENT RESTART (v1.7 go-live) ===")
    time.sleep(8)  # let the submitting job's done-state land
    pids = agent_pids()
    log("agent pids found: %s" % pids)
    if not pids:
        log("FAIL: no agent process found -- nothing killed, "
            "nothing relaunched")
        return 1
    for pid in pids:
        r = subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                           capture_output=True, text=True,
                           timeout=20)
        log("taskkill %d -> rc %d" % (pid, r.returncode))
    # Wait for the port to go quiet (old agent fully down,
    # instance lock released with the process).
    for i in range(30):
        if not port_answering():
            break
        time.sleep(1)
    log("port answering after kill: %s" % port_answering())
    if port_answering():
        log("FAIL: old agent still answering -- NOT relaunching "
            "(a second agent could not take the lock anyway)")
        return 1
    subprocess.Popen(["cmd", "/c", "start", "Joe Link", BAT],
                     cwd=AGENT_DIR)
    log("relaunched RUN-JOE-LINK.bat")
    ver = None
    for i in range(45):
        ver = status_version()
        if ver:
            break
        time.sleep(2)
    log("new agent version: %s" % ver)
    if ver != "1.7":
        log("FAIL: expected 1.7, got %r" % (ver,))
        return 1
    ok = watch_ok()
    log("/watch route answers 200: %s" % ok)
    log("=== SUCCESS: agent v1.7 live, watch page %s ==="
        % ("live" if ok else "NOT answering"))
    return 0 if ok else 1


try:
    sys.exit(main())
except Exception as e:
    log("FATAL: %r" % (e,))
    sys.exit(1)
'''


def disk_version():
    try:
        with open(AGENT_PY, encoding="utf-8",
                  errors="replace") as f:
            head = f.read(200000)
        m = re.search(r'VERSION\s*=\s*"([^"]+)"', head)
        return m.group(1) if m else None
    except OSError:
        return None


def main():
    print("=== AGENT RESTART v1.7 ===", flush=True)
    v = disk_version()
    print("disk joe-link.py VERSION: %s" % v, flush=True)
    if v != "1.7":
        print("ABORT: disk file is not v1.7 -- the agent "
              "would just relaunch the old version. Nothing "
              "touched.", flush=True)
        return 1
    if not os.path.isfile(BAT):
        print("ABORT: RUN-JOE-LINK.bat not found at %s" % BAT,
              flush=True)
        return 1
    with open(HELPER, "w", encoding="utf-8") as f:
        f.write(HELPER_CODE)
    print("helper written: %s" % HELPER, flush=True)
    # Fresh result file for this run.
    try:
        with open(RESULT, "w", encoding="utf-8") as f:
            f.write("")
    except OSError:
        pass
    DETACHED_PROCESS = 0x00000008
    CREATE_NEW_PROCESS_GROUP = 0x00000200
    subprocess.Popen(
        [sys.executable, HELPER],
        creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, cwd=AGENT_DIR, close_fds=True)
    print("helper launched detached -- it closes the agent, "
          "waits, reopens it, and verifies v1.7 + /watch. "
          "Result lands in restart-v17-result.txt.", flush=True)
    print("=== JOB DONE (helper runs on its own now) ===",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
