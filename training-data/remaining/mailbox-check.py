import json, subprocess, sys

WM = "2026-11-20T02:23:55Z"

def call(args):
    r = subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder",
                        "--arguments-json", json.dumps(args)],
                       capture_output=True, text=True, timeout=120)
    out = json.loads(r.stdout)
    return json.loads(out["result"]["content"][0]["text"])

def list_all(path, recursive):
    entries, args = [], {"path": path, "recursive": recursive}
    while True:
        res = call(args)
        entries.extend(res.get("entries", []))
        if not res.get("has_more"): break
        args = {"cursor": res["cursor"]}
    return entries

new = []
for path, rec in [("/Shadowpixel/mailbox", False),
                  ("/Shadowpixel/mailbox/to-joe", True),
                  ("/Shadowpixel/mailbox/board", True)]:
    for e in list_all(path, rec):
        mt = e.get("modified_time") or e.get("client_modified") or ""
        if e.get(".tag") == "file" and mt > WM:
            new.append((mt, e.get("path_display") or e.get("path_lower")))
new.sort()
for mt, p in new:
    print(mt, p)
print(f"TOTAL_NEW={len(new)}")
