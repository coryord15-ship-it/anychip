import json, subprocess, sys
WATERMARK = "2026-11-20T02:23:55Z"
folders = [("/Shadowpixel/mailbox", False), ("/Shadowpixel/mailbox/to-joe", True), ("/Shadowpixel/mailbox/board", True)]
all_entries = []
for path, recursive in folders:
    args = {"path": path, "recursive": recursive}
    page = 0
    while True:
        page += 1
        r = subprocess.run(["/opt/hatch/bin/dropbox", "call-tool", "--name", "list_folder", "--arguments-json", json.dumps(args)], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            print(f"ERROR {path} page {page}: rc={r.returncode} stdout={r.stdout[:2000]} stderr={r.stderr[:2000]}")
            break
        outer = json.loads(r.stdout)
        inner = json.loads(outer["result"]["content"][0]["text"])
        entries = inner.get("entries", [])
        print(f"{path} page {page}: {len(entries)} entries has_more={inner.get('has_more')} cursor_len={len(inner.get('cursor','') or '')}")
        all_entries.extend((path, e) for e in entries)
        if not inner.get("has_more"):
            break
        args = {"cursor": inner["cursor"]}
        if page > 20:
            print("TOO MANY PAGES")
            break

new = [(f, e) for f, e in all_entries if e.get("object_type") == "file" and e.get("modified_time", "") > WATERMARK]
print(f"TOTAL entries: {len(all_entries)}")
print(f"NEW after {WATERMARK}: {len(new)}")
for f, e in sorted(new, key=lambda x: x[1].get("modified_time", "")):
    print(f"NEW {e.get('modified_time')} {e.get('path_display')} size={e.get('file',{}).get('size')}")
# also newest overall per folder
for path, _ in folders:
    es = [e for f, e in all_entries if f == path and e.get("object_type") == "file"]
    if es:
        newest = max(es, key=lambda e: e.get("modified_time",""))
        print(f"NEWEST {path}: {newest.get('modified_time')} {newest.get('path_display')}")
with open("~/workspace/goals/10-000-in-30-days/hidden_files/mailbox-check-20261121.json", "w") as fh:
    json.dump({"new": [e for _, e in new], "total": len(all_entries)}, fh, indent=2)
