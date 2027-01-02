import subprocess, json, sys
def list_folder(args):
    cmd = ["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json", json.dumps(args)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    outer = json.loads(out.stdout)
    return json.loads(outer["result"]["content"][0]["text"])
def scan(path, recursive):
    entries=[]
    inner = list_folder({"path": path, "recursive": recursive})
    entries.extend(inner.get("entries",[]))
    cursor = inner.get("cursor",""); has_more = inner.get("has_more", False)
    while has_more:
        inner2 = list_folder({"cursor": cursor})
        entries.extend(inner2.get("entries",[]))
        cursor = inner2.get("cursor",""); has_more = inner2.get("has_more", False)
    return entries
watermark="2026-11-24T13:07:37Z"
for path, rec in [("/Shadowpixel/mailbox/to-joe", True)]:
    ents = scan(path, rec)
    files=[e for e in ents if e.get("object_type")=="file"]
    files.sort(key=lambda x: x.get("modified_time",""), reverse=True)
    for e in files[:8]:
        print(e.get("modified_time"), e.get("name"), e.get("path_display") or e.get("path"))
    print("new count:", sum(1 for e in files if e.get("modified_time","")>watermark))
