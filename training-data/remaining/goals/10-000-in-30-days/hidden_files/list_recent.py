import subprocess, json
def list_folder(path, recursive):
    entries=[]
    args={"path": path, "recursive": recursive}
    while True:
        cmd=["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json", json.dumps(args)]
        out=subprocess.check_output(cmd, text=True)
        outer=json.loads(out)
        inner=json.loads(outer["result"]["content"][0]["text"])
        entries.extend(inner.get("entries",[]))
        if inner.get("has_more"):
            args={"cursor": inner.get("cursor")}
            continue
        break
    return entries

for path, rec in [("/Shadowpixel/mailbox/to-joe", True)]:
    ents=list_folder(path, rec)
    ents_sorted=sorted(ents, key=lambda e: e.get("modified_time",""), reverse=True)
    for e in ents_sorted[:10]:
        print(e.get("modified_time"), e.get("object_type"), e.get("path_display"))
