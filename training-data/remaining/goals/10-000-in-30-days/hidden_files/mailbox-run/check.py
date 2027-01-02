import json, subprocess, sys, os

WATERMARK_PATH = os.path.expanduser("~/workspace/goals/10-000-in-30-days/hidden_files/mailbox-watermark.txt")
OUT_PATH = os.path.expanduser("~/workspace/goals/10-000-in-30-days/hidden_files/mailbox-run/summary.json")

with open(WATERMARK_PATH) as f:
    watermark = f.read().strip()
print(f"WATERMARK={watermark}")

def call_list(args):
    r = subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json", json.dumps(args)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return {"error": f"rc={r.returncode} stderr={r.stderr[:2000]} stdout={r.stdout[:2000]}"}
    try:
        outer = json.loads(r.stdout)
    except Exception as e:
        return {"error": f"outer parse fail {e}: {r.stdout[:2000]}"}
    # outer may be {"ok":true,"result":{"content":[{"text":"..."}]}} 
    try:
        text = outer["result"]["content"][0]["text"]
        inner = json.loads(text)
        return inner
    except Exception as e:
        return {"error": f"inner parse fail {e}: {str(outer)[:2000]}"}

folders = [
    ("/Shadowpixel/mailbox", False),
    ("/Shadowpixel/mailbox/to-joe", True),
    ("/Shadowpixel/mailbox/board", True),
]

all_entries = []
errors = []
for path, rec in folders:
    args = {"path": path, "recursive": rec}
    pages = 0
    while True:
        pages += 1
        inner = call_list(args)
        if "error" in inner:
            errors.append({"folder": path, "page": pages, "error": inner["error"]})
            print(f"ERROR folder={path} page={pages}: {inner['error'][:500]}")
            break
        entries = inner.get("entries", [])
        all_entries.extend(entries)
        has_more = inner.get("has_more", False)
        cursor = inner.get("cursor", "")
        print(f"folder={path} page={pages} entries={len(entries)} has_more={has_more} cursor_len={len(cursor) if cursor else 0}")
        if has_more and cursor:
            args = {"cursor": cursor}
            if pages > 20:
                errors.append({"folder": path, "error": "too many pages"})
                break
            continue
        break

# Filter new file entries
new_items = []
for e in all_entries:
    if e.get("object_type") != "file":
        continue
    mt = e.get("modified_time","")
    if mt > watermark:
        new_items.append({"name": e.get("name"), "path_display": e.get("path_display"), "path": e.get("path"), "modified_time": mt, "size": (e.get("file") or {}).get("size")})

new_items.sort(key=lambda x: x["modified_time"])
summary = {"watermark": watermark, "total_entries_seen": len(all_entries), "new_items": new_items, "errors": errors, "newest_modified": max([x["modified_time"] for x in new_items], default=None)}
with open(OUT_PATH,"w") as f:
    json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
