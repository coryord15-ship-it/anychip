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

ents=list_folder("/Shadowpixel/mailbox/to-joe", True)
ents_sorted=sorted(ents, key=lambda e: e.get("modified_time",""), reverse=True)
for e in ents_sorted[:5]:
    print(json.dumps(e, indent=2))
