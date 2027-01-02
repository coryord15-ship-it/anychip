import subprocess, json, sys, os
BASE=os.path.expanduser("~/workspace/goals/shared-gpu-queue-via-dropbox/hidden_files/watch-run")

def call(args):
    out=subprocess.check_output(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)], timeout=120).decode()
    outer=json.loads(out)
    # result content text is json string
    txt=outer["result"]["content"][0]["text"]
    return json.loads(txt)

def list_all(path, recursive=True):
    entries=[]
    args={"path":path,"recursive":recursive,"max_results":300}
    while True:
        r=call(args)
        entries.extend(r.get("entries",[]))
        cur=r.get("cursor")
        # MCP may indicate more via cursor? Check keys
        # If entries <300 and no has_more flag, assume done; but API returns cursor always? Previous output had cursor even (?) Try: if len page <300 break
        page_len=len(r.get("entries",[]))
        if page_len<300:
            break
        if not cur:
            break
        args={"cursor":cur}
    return entries

def summarize(name, entries):
    files=[e for e in entries if e.get("object_type")=="file"]
    files_sorted=sorted(files, key=lambda e: e.get("modified_time",""))
    print(f"{name}: total_entries={len(entries)} files={len(files)}")
    if files_sorted:
        print(f"  newest file: {files_sorted[-1].get('modified_time')} {files_sorted[-1].get('path')}")
    answers=[e for e in files if e.get("path","").endswith("/output/answer.md")]
    answers_sorted=sorted(answers, key=lambda e: e.get("modified_time",""))
    print(f"  answer.md count={len(answers_sorted)}")
    for a in answers_sorted:
        print(f"    ANSWER {a.get('modified_time')} {a.get('path')}")
    return files_sorted, answers_sorted

all_files=[]
for label, path in [("sp-joe","/Shadowpixel/sp-joe")]:
    e=list_all(path, True)
    json.dump(e, open(os.path.join(BASE,f"{label}.json"),"w"), indent=2)
    f,a=summarize(label,e)
    all_files.extend(f)

# sp-media top-level
top=list_all("/Shadowpixel/sp-media", False)
json.dump(top, open(os.path.join(BASE,"sp-media-top.json"),"w"), indent=2)
print("sp-media top:", [(x.get("name"), x.get("object_type")) for x in top])
cats=[x for x in top if x.get("object_type")=="folder"]
for c in cats:
    # path in ns form
    p=c.get("path")
    # convert ns path to fq? list_folder accepts ns_path
    e=list_all(p, True)
    json.dump(e, open(os.path.join(BASE,f"sp-media-{c.get('name')}.json"),"w"), indent=2)
    f,a=summarize(f"sp-media/{c.get('name')}", e)
    all_files.extend(f)

all_files_sorted=sorted(all_files, key=lambda e: e.get("modified_time",""))
print("OVERALL newest 10:")
for f in all_files_sorted[-10:]:
    print(f"  {f.get('modified_time')} {f.get('path')}")
