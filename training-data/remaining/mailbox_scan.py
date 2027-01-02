import subprocess, json, sys
def call(args):
    r = subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json", json.dumps(args)], capture_output=True, text=True)
    if r.returncode!=0:
        print("ERR", r.stdout, r.stderr, file=sys.stderr); return None
    outer=json.loads(r.stdout)
    # outer may be wrapped? In earlier output, stdout was JSON with ok/result
    # Actually exec wrapper gave stdout string containing that JSON
    try:
        inner_text = outer["result"]["content"][0]["text"]
    except Exception as e:
        print("parse outer fail", e, outer, file=sys.stderr); return None
    return json.loads(inner_text)

def list_all(path, recursive):
    entries=[]
    data=call({"path":path,"recursive":recursive})
    if data is None: return entries
    entries.extend(data.get("entries",[]))
    cursor=data.get("cursor","")
    # has_more not explicitly shown? cursor empty indicates end in earlier root/board, non-empty in to-joe
    # Loop while cursor and entries returned - use list_folder with cursor per task instructions
    seen_cursors=set()
    while cursor and cursor not in seen_cursors:
        seen_cursors.add(cursor)
        data2=call({"cursor":cursor})
        if data2 is None: break
        new_entries=data2.get("entries",[])
        entries.extend(new_entries)
        new_cursor=data2.get("cursor","")
        if new_cursor==cursor or not new_entries:
            # still update?
            cursor=new_cursor
            break
        cursor=new_cursor
    return entries

watermark="2026-11-20T02:23:55Z"
for path, rec in [("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]:
    ents=list_all(path, rec)
    print(f"=== {path} total={len(ents)}")
    new=[e for e in ents if e.get("object_type")=="file" and e.get("modified_time","")>watermark]
    print(f"NEW count={len(new)}")
    for e in sorted(new, key=lambda x: x["modified_time"]):
        print(e["modified_time"], e.get("path_display") or e.get("path"), e.get("name"))
    # also show max modified
    if ents:
        print("MAX", max(e.get("modified_time","") for e in ents))
