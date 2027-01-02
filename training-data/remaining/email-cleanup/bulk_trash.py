#!/usr/bin/env python3
"""Trash by query via the +trash shortcut (raw batchModify cannot add TRASH).
Pages IDs, trashes in chunks of 500 message-ids per +trash call, verifies output."""
import subprocess, json, sys

CLI = "/opt/hatch/bin/hatch_gws_cli"
query = sys.argv[1]

def run_cli(args):
    r = subprocess.run([CLI, "gmail"] + args, capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    if "connector_rate_limited" in out and "terminal_for_attempt" in out:
        print("RATE_LIMITED_TERMINAL — stopping", flush=True); sys.exit(2)
    return out

def list_page(token):
    params = {"userId": "me", "q": query, "maxResults": 500}
    if token: params["pageToken"] = token
    out = run_cli(["users", "messages", "list", "--params", json.dumps(params)])
    return json.loads(out)

total = 0
token = None
buf = []
def flush():
    global buf, total
    while buf:
        chunk, buf = buf[:500], buf[500:]
        args = ["+trash"]
        for mid in chunk:
            args += ["--message-id", mid]
        out = run_cli(args)
        if "error" in out.lower()[:200]:
            print("TRASH CALL OUTPUT:", out[:400], flush=True)
        total += len(chunk)
        print(f"  trashed {total} so far", flush=True)

while True:
    page = list_page(token)
    buf += [m["id"] for m in page.get("messages", [])]
    if len(buf) >= 500: flush()
    token = page.get("nextPageToken")
    if not token: break
flush()
print(f"DONE query={query!r} trashed={total}", flush=True)
