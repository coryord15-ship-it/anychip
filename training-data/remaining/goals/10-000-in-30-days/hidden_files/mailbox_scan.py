import json, subprocess, sys
WM="2026-11-25T00:04:22Z"
def call(args):
    r=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)],capture_output=True,text=True,timeout=120)
    outer=json.loads(r.stdout)
    inner=json.loads(outer["result"]["content"][0]["text"])
    return inner
def scan(path, rec):
    args={"path":path,"recursive":rec}
    all_entries=[]
    while True:
        inner=call(args)
        all_entries.extend(inner.get("entries",[]))
        if inner.get("has_more") and inner.get("cursor"):
            args={"cursor":inner["cursor"]}
        else:
            break
    return all_entries
new=[]
total=0
for path,rec in [("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]:
    ents=scan(path,rec)
    total+=len(ents)
    for e in ents:
        if e.get("object_type")=="file" and e.get("modified_time","")>WM:
            new.append({"name":e.get("name"),"modified_time":e.get("modified_time"),"path_display":e.get("path_display"),"size":(e.get("file") or {}).get("size")})
    print(f"{path}: {len(ents)} entries scanned", file=sys.stderr)
new.sort(key=lambda x:x["modified_time"])
print(json.dumps({"total":total,"new":new},indent=2))
with open("~/workspace/goals/10-000-in-30-days/hidden_files/mailbox-scan-20261124-2212.json","w") as f:
    json.dump({"total":total,"new":new},f,indent=2)
