import json, re
seen=json.load(open("~/workspace/mailbox-in/seen-state.json"))
files_seen=seen.get("files", seen)  # fallback
# also top-level stray keys in seen seem duplicates?
print("seen files count", len(files_seen))
# load lists
tojoe=json.load(open("~/workspace/mailbox-in/list-to-joe-20261110.json"))
root=json.load(open("~/workspace/mailbox-in/list-root-20261110.json"))
print("tojoe", len(tojoe), "root", len(root))

def rel_tojoe(e):
    p=e.get("path","")
    # ns:123//Shadowpixel/mailbox/to-joe/<rel>
    m=re.search(r"/mailbox/to-joe/(.+)$", p)
    return m.group(1) if m else e.get("name")

new=[]
changed=[]
for e in tojoe:
    if e.get("object_type")!="file": continue
    key=rel_tojoe(e)
    size=(e.get("file") or {}).get("size")
    if key not in files_seen:
        new.append(("to-joe",key,size,e.get("path")))
    elif files_seen[key]!=size:
        changed.append(("to-joe",key,size,files_seen[key]))

for e in root:
    if e.get("object_type")!="file": continue
    key=f"root/{e.get('name')}"
    size=(e.get("file") or {}).get("size")
    if key not in files_seen:
        new.append(("root",key,size,e.get("path")))
    elif files_seen[key]!=size:
        changed.append(("root",key,size,files_seen[key]))

print("NEW", len(new))
for x in sorted(new): print(x)
print("CHANGED", len(changed))
for x in sorted(changed): print(x)
