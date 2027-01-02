# agent-restart-v19: restart the Joe Link agent so the
# v1.9 file already synced to disk goes live. Same shape
# as agent-restart-v17 (Cory's Dec 9 2026 order: "set a
# script that closes it waits then reopens it"), extended
# for v1.9's two extra read-only listeners (PORT+1 = the
# v0 page, PORT+2 = the Lovable page).
#
# Shape: this job does almost nothing itself -- it verifies
# the disk file is v1.9 (fail-closed), writes a detached
# helper, launches it, and exits. The HELPER (which survives
# the agent's death because it is spawned detached, in its
# own process group, with no inherited handles) waits for
# this job's done-state to be written, kills the agent
# process by exact PID (identity verified by command line),
# waits for port 8799 to go quiet, relaunches
# RUN-JOE-LINK.bat the same way Cory's double-click does,
# and verifies the new agent answers with version 1.9, a
# live /watch route, and live page + /watch-data routes on
# ports 8800 and 8801. The helper logs its result to
# restart-v19-result.txt in the agent folder.
import os
import re
import subprocess
import sys

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
AGENT_PY = os.path.join(AGENT_DIR, "joe-link.py")
BAT = os.path.join(AGENT_DIR, "RUN-JOE-LINK.bat")
RESULT = os.path.join(AGENT_DIR, "restart-v19-result.txt")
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
RESULT = os.path.join(AGENT_DIR, "restart-v19-result.txt")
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


def http_status(url):
    op = urllib.request.build_opener(
        urllib.request.ProxyHandler({}))
    try:
        with op.open(url, timeout=5) as r:
            return r.status
    except Exception:
        return None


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


def wait_http(url, tries=15, delay=2):
    """Poll a URL until it answers 200 or tries run out."""
    for i in range(tries):
        if http_status(url) == 200:
            return True
        time.sleep(delay)
    return http_status(url) == 200


def main():
    log("=== AGENT RESTART (v1.9 go-live) ===")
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
    if ver != "1.9":
        log("FAIL: expected 1.9, got %r" % (ver,))
        return 1
    ok_watch = wait_http("http://127.0.0.1:8799/watch")
    log("8799 /watch answers 200: %s" % ok_watch)
    checks = {}
    for port in (8800, 8801):
        for path in ("/", "/watch", "/watch-data"):
            url = "http://127.0.0.1:%d%s" % (port, path)
            checks[url] = wait_http(url, tries=10, delay=2)
            log("%s answers 200: %s" % (url, checks[url]))
    ok_data = wait_http("http://127.0.0.1:8799/watch-data")
    log("8799 /watch-data answers 200: %s" % ok_data)
    all_ok = ok_watch and ok_data and all(checks.values())
    log("=== %s: agent v1.9 live; watch=%s data=%s "
        "extra listeners all-ok=%s ==="
        % ("SUCCESS" if all_ok else "PARTIAL FAIL",
           ok_watch, ok_data, all(checks.values())))
    return 0 if all_ok else 1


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
    print("=== AGENT RESTART v1.9 ===", flush=True)
    v = disk_version()
    print("disk joe-link.py VERSION: %s" % v, flush=True)
    if v != "1.9":
        print("ABORT: disk file is not v1.9 -- the agent "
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
          "waits, reopens it, and verifies v1.9 + /watch + "
          "ports 8800/8801. Result lands in "
          "restart-v19-result.txt.", flush=True)
    print("=== JOB DONE (helper runs on its own now) ===",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
