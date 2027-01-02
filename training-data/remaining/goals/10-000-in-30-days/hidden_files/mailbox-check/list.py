import subprocess, json, sys
def call(args):
    r=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)], capture_output=True, text=True)
    if r.returncode!=0:
        print("ERR", r.stdout, r.stderr, file=sys.stderr); sys.exit(1)
    outer=json.loads(r.stdout)
    inner=json.loads(outer["result"]["content"][0]["text"])
    return inner

def list_all(path, recursive):
    entries=[]
    inner=call({"path":path,"recursive":recursive})
    entries.extend(inner.get("entries",[]))
    # API in this connector: has_more? check keys
    print(f"first page {path} keys={list(inner.keys())} count={len(entries)} has_more={inner.get('has_more')} cursor_len={len(inner.get('cursor',''))}", file=sys.stderr)
    cursor=inner.get("cursor","")
    has_more=inner.get("has_more", False)
    # Some implementations return cursor non-empty even when done? follow spec: when has_more true, call with cursor
    while has_more and cursor:
        inner=call({"cursor":cursor})
        entries.extend(inner.get("entries",[]))
        print(f" next page count total={len(entries)} has_more={inner.get('has_more')}", file=sys.stderr)
        cursor=inner.get("cursor","")
        has_more=inner.get("has_more", False)
    return entries

watermark="2026-11-20T02:23:55Z"
all_entries=[]
for path, rec in [("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]:
    e=list_all(path, rec)
    all_entries.extend(e)
    print(path, len(e))

new=[e for e in all_entries if e.get("object_type")=="file" and e.get("modified_time","")>watermark]
new_sorted=sorted(new, key=lambda x: x["modified_time"])
print(f"TOTAL {len(all_entries)} NEW {len(new_sorted)}")
for e in new_sorted:
    print(e["modified_time"], e.get("path_display") or e.get("path"), e.get("file",{}).get("size"))
with open("~/workspace/goals/10-000-in-30-days/hidden_files/mailbox-check/new_items.json","w") as f:
    json.dump(new_sorted,f,indent=2)
