import subprocess, json, sys
def call(args):
    r=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)],capture_output=True,text=True)
    outer=json.loads(r.stdout)
    return json.loads(outer["result"]["content"][0]["text"])
folders=[("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]
all_e=[]
for path,rec in folders:
    inner=call({"path":path,"recursive":rec})
    es=inner.get("entries",[]); all_e.extend(es)
    while inner.get("has_more"):
        inner=call({"cursor":inner.get("cursor")}); all_e.extend(inner.get("entries",[]))
files=[e for e in all_e if e.get("object_type")=="file"]
files_sorted=sorted(files, key=lambda x: x.get("modified_time",""))
for e in files_sorted[-10:]:
    print(e.get("modified_time"), e.get("path_display"))
print("total files", len(files))
