#!/usr/bin/env python3
"""Submit a Joe Link job body file to the Windows agent and wait for it.

Usage: submit_job.py <name> <body_file> <timeout_s> [poll_s] [max_wait_s]
Prints the job id, then polls until the job reaches a terminal state and
prints the final state plus the job's output (last 6000 chars).
Exit 0 if state == done, 1 otherwise, 2 on local timeout.
"""
import json
import os
import subprocess
import sys
import time

BASE = "http://<tailscale-ip>:8799"


def proxy():
    return os.environ.get("HTTPS_PROXY", "").rsplit(":", 1)[0] + ":3130"


def req(method, path, payload=None, timeout=30):
    cmd = ["curl", "-s", "-x", proxy(), "-m", str(timeout), "-X", method]
    stdin_data = None
    if payload is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", "@-"]
        stdin_data = json.dumps(payload)
    cmd.append(BASE + path)
    out = subprocess.run(cmd, capture_output=True, text=True,
                         input=stdin_data, timeout=timeout + 10)
    return out.stdout


def main():
    name, body_file = sys.argv[1], sys.argv[2]
    timeout_s = int(sys.argv[3])
    poll_s = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    max_wait = int(sys.argv[5]) if len(sys.argv) > 5 else timeout_s + 900
    with open(body_file) as f:
        code = f.read()
    resp = req("POST", "/jobs", {"name": name, "code": code,
                                 "timeout_s": timeout_s}, timeout=60)
    print("SUBMIT resp:", resp[:400], flush=True)
    job_id = json.loads(resp)["id"]
    print("JOB_ID", job_id, flush=True)
    start = time.time()
    last = None
    while time.time() - start < max_wait:
        time.sleep(poll_s)
        raw = req("GET", f"/jobs/{job_id}")
        try:
            job = json.loads(raw)
        except Exception:
            print("poll parse error, raw:", raw[:200], flush=True)
            continue
        state = job.get("state")
        if state != last:
            print(f"[{int(time.time()-start)}s] state={state}", flush=True)
            last = state
        if state in ("done", "killed", "failed", "error", "timeout"):
            out = job.get("output_tail") or job.get("output") or ""
            print("FINAL_STATE", state, "exit_code", job.get("exit_code"),
                  flush=True)
            print("OUTPUT_BEGIN", flush=True)
            print(out[-6000:], flush=True)
            print("OUTPUT_END", flush=True)
            return 0 if state == "done" else 1
    print("LOCAL_TIMEOUT waiting for", job_id, flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
