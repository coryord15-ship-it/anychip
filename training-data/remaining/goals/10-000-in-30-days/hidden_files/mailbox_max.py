import json, subprocess, sys
folders=[("/Shadowpixel/mailbox",False),("/Shadowpixel/mailbox/to-joe",True),("/Shadowpixel/mailbox/board",True)]
def call(args):
    out=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)],capture_output=True,text=True)
    outer=json.loads(out.stdout); return json.loads(outer["result"]["content"][0]["text"])
for path,rec in folders:
    args={"path":path,"recursive":rec}; mx=[]; pages=0; hm=[]
    while True:
        inner=call(args); pages+=1; hm.append(inner.get("has_more"))
        for e in inner.get("entries",[]):
            if e.get("object_type")=="file": mx.append((e.get("modified_time"),e.get("path_display")))
        if inner.get("has_more") and inner.get("cursor"): args={"cursor":inner["cursor"]}
        else: break
    mx.sort()
    print(path, "pages",pages,"has_more",hm,"files",len(mx))
    for t,p in mx[-5:]: print(" ",t,p)
