import json, pathlib
home=pathlib.Path.home()
seen=json.loads((home/"workspace/mailbox-in/seen-state.json").read_text())
files_seen=seen.get("files",{})
def rel_from_path(e, prefix):
    p=e.get("path_display") or e.get("path","")
    # path like ns:1711064259//Shadowpixel/mailbox/to-joe/...
    idx=p.find(prefix)
    if idx>=0:
        return p[idx+len(prefix):]
    return e.get("name")
tojoe=json.loads((home/"workspace/mailbox-in/listing-tojoe.json").read_text())
root=json.loads((home/"workspace/mailbox-in/listing-root.json").read_text())
new=[]
for e in tojoe:
    if e.get("object_type")!="file": continue
    rel=rel_from_path(e, "/Shadowpixel/mailbox/to-joe/")
    size=e.get("file",{}).get("size")
    if files_seen.get(rel)!=size:
        new.append(("tojoe", rel, size))
for e in root:
    if e.get("object_type")!="file": continue
    name=e.get("name"); size=e.get("file",{}).get("size")
    if seen.get(f"root/{name}")!=size:
        new.append(("root", name, size))
print(f"NEW/CHANGED {len(new)}")
for x in sorted(new):
    print(x)
