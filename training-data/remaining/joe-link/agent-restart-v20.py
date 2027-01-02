# agent-restart-v20: restart the Joe Link agent so the
# v2.0 file already synced to disk goes live. Same shape
# as agent-restart-v19: this job verifies the disk file is
# v2.0 (VERSION + sha256, fail-closed), writes a detached
# helper, launches it, and exits. The HELPER waits for this
# job's done-state, kills the agent by exact PID (identity
# verified by command line, taskkill /F, no /T), waits for
# port 8799 to go quiet, relaunches RUN-JOE-LINK.bat, and
# verifies: /status version 2.0, /watch 200, /watch-data
# 200 on 8799, and ports 8800/8801 dark (v2.0 cut the two
# comparison listeners). Result lands in
# restart-v20-result.txt in the agent folder.
import hashlib
import os
import re
import subprocess
import sys

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
AGENT_PY = os.path.join(AGENT_DIR, "joe-link.py")
BAT = os.path.join(AGENT_DIR, "RUN-JOE-LINK.bat")
RESULT = os.path.join(AGENT_DIR, "restart-v20-result.txt")
HELPER = os.path.join(JOB_DIR, "restart_helper.py")
EXPECTED_VERSION = "2.0"
EXPECTED_SHA256 = ("d632600387cfd726719fde87c41775f87b680a54b"
                   "fe38f305ec5ae93bfafb59e")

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
RESULT = os.path.join(AGENT_DIR, "restart-v20-result.txt")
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


def port_answering(port=PORT):
    s = socket.socket()
    s.settimeout(2)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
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
    log("=== AGENT RESTART (v2.0 go-live) ===")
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
    if ver != "2.0":
        log("FAIL: expected 2.0, got %r" % (ver,))
        return 1
    ok_watch = wait_http("http://127.0.0.1:8799/watch")
    log("8799 /watch answers 200: %s" % ok_watch)
    ok_data = wait_http("http://127.0.0.1:8799/watch-data")
    log("8799 /watch-data answers 200: %s" % ok_data)
    # v2.0: the comparison listeners are cut -- 8800 and
    # 8801 must NOT answer.
    dark = {}
    for port in (8800, 8801):
        dark[port] = not port_answering(port)
        log("port %d dark (no answer): %s" % (port, dark[port]))
    all_ok = ok_watch and ok_data and all(dark.values())
    log("=== %s: agent v2.0 live; watch=%s data=%s "
        "8800/8801 dark=%s ==="
        % ("SUCCESS" if all_ok else "PARTIAL FAIL",
           ok_watch, ok_data, all(dark.values())))
    return 0 if all_ok else 1


try:
    sys.exit(main())
except Exception as e:
    log("FATAL: %r" % (e,))
    sys.exit(1)
'''


def disk_version_and_hash():
    try:
        with open(AGENT_PY, "rb") as f:
            data = f.read()
        m = re.search(rb'VERSION\s*=\s*"([^"]+)"',
                      data[:200000])
        ver = m.group(1).decode() if m else None
        return ver, hashlib.sha256(data).hexdigest()
    except OSError:
        return None, None


def main():
    print("=== AGENT RESTART v2.0 ===", flush=True)
    v, h = disk_version_and_hash()
    print("disk joe-link.py VERSION: %s" % v, flush=True)
    print("disk joe-link.py sha256: %s" % h, flush=True)
    if v != EXPECTED_VERSION or h != EXPECTED_SHA256:
        print("ABORT: disk file is not the verified v2.0 "
              "build -- the agent would just relaunch the "
              "wrong file. Nothing touched.", flush=True)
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
          "waits, reopens it, and verifies v2.0 + /watch + "
          "/watch-data on 8799 and ports 8800/8801 dark. "
          "Result lands in restart-v20-result.txt.",
          flush=True)
    print("=== JOB DONE (helper runs on its own now) ===",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
