import json, pathlib, subprocess, sys
base=pathlib.Path("~/workspace/goals/10-000-in-30-days/hidden_files")
wm="2026-11-20T02:23:55Z"
def call(args):
    out=subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)], capture_output=True, text=True, timeout=120)
    if out.returncode!=0:
        print("CLI fail", out.returncode, out.stderr[:500], out.stdout[:500]); sys.exit(1)
    data=json.loads(out.stdout)
    return json.loads(data["result"]["content"][0]["text"])

all_entries=[]
# continue to-joe from saved first page
first=json.loads(json.loads((base/"mailbox-list-tojoe.json").read_text())["result"]["content"][0]["text"])
all_entries.extend(first.get("entries",[]))
cursor=first.get("cursor","")
has_more=first.get("has_more",False)
page=1
while has_more and cursor:
    page+=1
    inner=call({"cursor": cursor})
    print(f"page {page}: {len(inner.get('entries',[]))} entries has_more={inner.get('has_more')}")
    all_entries.extend(inner.get("entries",[]))
    cursor=inner.get("cursor","")
    has_more=inner.get("has_more",False)
    if page>10:
        print("too many pages, stop"); break
print("total to-joe entries:", len(all_entries))
news=[e for e in all_entries if e.get("object_type")=="file" and e.get("modified_time","")>wm]
print("NEW after watermark:", len(news))
for e in sorted(news, key=lambda x: x.get("modified_time","")):
    print(e.get("modified_time"), e.get("name"), e.get("path"))
# also newest overall
files=[e for e in all_entries if e.get("object_type")=="file"]
for e in sorted(files, key=lambda x: x.get("modified_time",""), reverse=True)[:3]:
    print("newest:", e.get("modified_time"), e.get("name"))
