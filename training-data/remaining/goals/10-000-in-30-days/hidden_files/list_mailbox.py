import subprocess, json, sys
def call(args):
    r=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)],capture_output=True,text=True)
    if r.returncode!=0:
        print(f"ERR {args} rc={r.returncode} {r.stdout[:500]} {r.stderr[:500]}",file=sys.stderr); return None
    outer=json.loads(r.stdout)
    inner=json.loads(outer["result"]["content"][0]["text"])
    return inner

folders=[("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]
all_entries=[]
for path,rec in folders:
    inner=call({"path":path,"recursive":rec})
    if inner is None: continue
    entries=inner.get("entries",[])
    all_entries.extend(entries)
    while inner.get("has_more"):
        cur=inner.get("cursor")
        inner=call({"cursor":cur})
        if inner is None: break
        all_entries.extend(inner.get("entries",[]))
    print(f"{path}: total so far {len(all_entries)}",file=sys.stderr)

watermark="2026-11-20T02:23:55Z"
new=[e for e in all_entries if e.get("object_type")=="file" and e.get("modified_time","")>watermark]
new_sorted=sorted(new, key=lambda x: x.get("modified_time",""))
print(json.dumps({"total":len(all_entries),"new_count":len(new_sorted),"new":new_sorted},indent=2))
