import subprocess, json
def list_folder(args):
    out=[]; cur=args.copy()
    while True:
        res=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(cur)], capture_output=True, text=True)
        outer=json.loads(res.stdout); inner=json.loads(outer["result"]["content"][0]["text"])
        out.extend(inner.get("entries",[]))
        if inner.get("has_more"):
            cur={"cursor": inner.get("cursor")}; continue
        break
    return out
for path, rec in [("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]:
    entries=list_folder({"path":path,"recursive":rec})
    files=[e for e in entries if e.get("object_type")=="file"]
    files_sorted=sorted(files, key=lambda x: x.get("modified_time",""), reverse=True)
    print(path, "newest 3:")
    for e in files_sorted[:3]:
        print(" ", e.get("modified_time"), e.get("path_display"))
