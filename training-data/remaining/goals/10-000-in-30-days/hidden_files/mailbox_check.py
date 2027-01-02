import json, subprocess, sys

WATERMARK = "2026-11-25T16:41:35Z"

def call(args):
    out = subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)], capture_output=True, text=True)
    if out.returncode != 0:
        print("ERR", out.stderr[:500], out.stdout[:500]); sys.exit(1)
    outer = json.loads(out.stdout)
    inner = json.loads(outer["result"]["content"][0]["text"])
    return inner

def list_all(path, recursive):
    entries = []
    r = call({"path": path, "recursive": recursive})
    entries.extend(r.get("entries", []))
    cursor = r.get("cursor","")
    has_more = r.get("has_more", bool(cursor))
    pages = 1
    while has_more and cursor:
        r = call({"cursor": cursor})
        entries.extend(r.get("entries", []))
        cursor = r.get("cursor","")
        has_more = r.get("has_more", False)
        pages += 1
        if pages > 50: break
    return entries, pages

all_new = []
for path, rec in [("/Shadowpixel/mailbox", False), ("/Shadowpixel/mailbox/to-joe", True), ("/Shadowpixel/mailbox/board", True)]:
    entries, pages = list_all(path, rec)
    files = [e for e in entries if e.get("object_type")=="file"]
    new = [e for e in files if e.get("modified_time","") > WATERMARK]
    print(f"{path}: {len(entries)} entries, {len(files)} files, {pages} pages, {len(new)} new")
    for e in new:
        print("  NEW:", e["modified_time"], e.get("path_display") or e.get("path"), e.get("file",{}).get("size"))
    all_new.extend(new)

print("TOTAL NEW:", len(all_new))
for e in sorted(all_new, key=lambda x: x["modified_time"]):
    print(e["modified_time"], e.get("path_display"))
