#!/usr/bin/env python3
"""Q-tip health check + conditional clean reload (coordinator, Dec 14 ~10:51 PM).
Cory is at the desktop GUI and the chat is frozen. Check the resident
llama-server: process alive? /health answers? real completion answers?
If down or wedged: kill ONLY the llama-server PID(s), relaunch detached on
the exact improved champion spec, verify with a real reply. Never pkill
anything else. Network watch on the server process."""
import json, os, signal, subprocess, sys, time, urllib.request, urllib.error

BIN = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
MODEL = "~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ARGS = ["-m", MODEL, "-ngl", "99", "--n-cpu-moe", "20", "-c", "131072",
        "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", "8080"]
ENV_EXTRA = {
    "HIPBLASLT_TENSILE_LIBPATH": "~/hipblaslt-override/library",
    "TENSILE_AUTO_GSU_ALGO": "1",
    "HIP_VISIBLE_DEVICES": "0",
}
LOG = "~/qtip-server.log"
BASE = "http://127.0.0.1:8080"

def hb(msg):
    print(f"[hb] {msg}", flush=True)

def server_pids():
    r = subprocess.run(["pgrep", "-f", "llama-server"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]

def http(path, payload=None, timeout=10):
    url = BASE + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode(errors="replace")

def health_ok():
    try:
        st, _ = http("/health", timeout=5)
        return st == 200
    except Exception:
        return False

def completion_ok(timeout=120):
    """Real generation test: a few tokens, must come back with content."""
    try:
        st, body = http("/completion",
                        {"prompt": "The capital of France is", "n_predict": 8,
                         "temperature": 0.0, "cache_prompt": False},
                        timeout=timeout)
        if st != 200:
            return False, f"status {st}"
        j = json.loads(body)
        content = (j.get("content") or "").strip()
        return (len(content) > 0), f"content={content!r}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"

def net_watch(pid):
    try:
        r = subprocess.run(["ss", "-tnp"], capture_output=True, text=True, timeout=15)
        bad = []
        for line in r.stdout.splitlines():
            if f"pid={pid}," in line:
                parts = line.split()
                for p in parts:
                    if p.count(":") >= 1 and ("127.0.0.1" in p or "[::1]" in p or p.startswith("0.0.0.0") or p == "*:*"):
                        continue
                # crude: flag lines whose peer is not loopback
                if "127.0.0.1" not in line.split("Peer Address:Port")[-1] if "Peer" in line else True:
                    pass
                bad.append(line.strip())
        # simpler + reliable: list all remote endpoints for the pid
        remotes = []
        for line in r.stdout.splitlines():
            if f"pid={pid}," in line:
                cols = line.split()
                if len(cols) >= 5:
                    peer = cols[4]
                    if not (peer.startswith("127.0.0.1") or peer.startswith("[::1]")):
                        remotes.append(peer)
        return remotes
    except Exception as e:
        return [f"netwatch-error: {e}"]

def launch():
    env = dict(os.environ)
    env.update(ENV_EXTRA)
    with open(LOG, "ab") as lf:
        p = subprocess.Popen([BIN] + ARGS, stdout=lf, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True, cwd="~")
    return p.pid

def wait_health(deadline_s):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if health_ok():
            return True
        time.sleep(10)
        hb(f"waiting health {int(time.time()-t0)}s")
    return health_ok()

def main():
    hb("qtip-health start")
    pids = server_pids()
    print(f"SERVER_PIDS_AT_START={pids}", flush=True)
    state = "down"
    if pids:
        if health_ok():
            ok, detail = completion_ok(timeout=120)
            print(f"COMPLETION_TEST={'OK' if ok else 'FAIL'} {detail}", flush=True)
            if ok:
                state = "healthy"
            else:
                state = "wedged"  # health answers but generation does not
        else:
            # a load may be in flight (scene closeout) - grace period
            hb("process exists, health not answering; grace wait up to 180s")
            if wait_health(180):
                ok, detail = completion_ok(timeout=120)
                print(f"COMPLETION_TEST_AFTER_GRACE={'OK' if ok else 'FAIL'} {detail}", flush=True)
                state = "healthy" if ok else "wedged"
            else:
                state = "wedged"
    print(f"INITIAL_STATE={state}", flush=True)

    if state == "healthy":
        pid = pids[0]
        print(f"QTIP_HEALTHY pid={pid} no action taken", flush=True)
        print(f"NONLOOPBACK_PEERS={net_watch(pid)}", flush=True)
        print("RESULT=ALREADY_HEALTHY", flush=True)
        return

    # down or wedged -> clean reload of ONLY the server pids
    for pid in server_pids():
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"SIGTERM sent to {pid}", flush=True)
        except ProcessLookupError:
            pass
    t0 = time.time()
    while time.time() - t0 < 30 and server_pids():
        time.sleep(2)
    for pid in server_pids():
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"SIGKILL sent to {pid}", flush=True)
        except ProcessLookupError:
            pass
    time.sleep(5)
    print(f"PIDS_AFTER_KILL={server_pids()}", flush=True)

    newpid = launch()
    print(f"LAUNCHED_PID={newpid} log={LOG}", flush=True)
    if not wait_health(1200):
        print("RESULT=RELOAD_FAILED health never answered", flush=True)
        try:
            with open(LOG) as f:
                print("SERVER_LOG_TAIL:\n" + "".join(f.readlines()[-30:]), flush=True)
        except Exception as e:
            print(f"log read failed: {e}", flush=True)
        return
    ok, detail = completion_ok(timeout=180)
    print(f"COMPLETION_TEST={'OK' if ok else 'FAIL'} {detail}", flush=True)
    print(f"NONLOOPBACK_PEERS={net_watch(newpid)}", flush=True)
    print(f"RESULT={'RELOADED_AND_VERIFIED' if ok else 'RELOADED_BUT_COMPLETION_FAILED'} pid={newpid}", flush=True)

if __name__ == "__main__":
    main()
