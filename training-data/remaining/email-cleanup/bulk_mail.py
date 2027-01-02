#!/usr/bin/env python3
"""Bulk Gmail cleanup: page a query's message IDs and batch-apply a label change.
Usage: bulk_mail.py '<query>' trash|archive [addLabelId]
Stops dead on a terminal rate-limit marker."""
import subprocess, json, sys, time

CLI = "/opt/hatch/bin/hatch_gws_cli"
query, action = sys.argv[1], sys.argv[2]
add_label = sys.argv[3] if len(sys.argv) > 3 else None

if action == "trash":
    add, remove = ["TRASH"], ["INBOX"]
elif action == "archive":
    add, remove = ([add_label] if add_label else []), ["INBOX"]
elif action == "label":
    add, remove = [add_label], []
else:
    sys.exit("unknown action")

def call(args, body=None):
    cmd = [CLI, "gmail"] + args
    if body is not None:
        cmd += ["--json", json.dumps(body)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    out = r.stdout + r.stderr
    if "connector_rate_limited" in out and "terminal_for_attempt" in out:
        print("RATE_LIMITED_TERMINAL — stopping", flush=True)
        sys.exit(2)
    return out

def list_page(token):
    params = {"userId": "me", "q": query, "maxResults": 500}
    if token:
        params["pageToken"] = token
    out = call(["users", "messages", "list", "--params", json.dumps(params)])
    try:
        return json.loads(out)
    except Exception:
        print("LIST PARSE FAIL:", out[:300], flush=True)
        sys.exit(3)

total = 0
token = None
buf = []
def flush():
    global buf, total
    while buf:
        chunk, buf = buf[:1000], buf[1000:]
        call(["users", "messages", "batchModify",
              "--params", json.dumps({"userId": "me"})],
             {"ids": chunk, "addLabelIds": add, "removeLabelIds": remove})
        total += len(chunk)
        print(f"  applied to {total} so far", flush=True)

while True:
    page = list_page(token)
    msgs = page.get("messages", [])
    buf += [m["id"] for m in msgs]
    if len(buf) >= 1000:
        flush()
    token = page.get("nextPageToken")
    if not token:
        break
flush()
print(f"DONE query={query!r} action={action} total={total}", flush=True)
