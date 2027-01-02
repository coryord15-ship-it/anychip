import json, subprocess, sys, os, re
BASE=os.path.expanduser("~/workspace/goals/shared-gpu-queue-via-dropbox/hidden_files/fullcheck-20261016-1000")
def call(name, args, output=None):
    cmd=["/opt/hatch/bin/dropbox","call-tool","--name",name,"--arguments-json",json.dumps(args)]
    if output: cmd+=["--output",output]
    r=subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode!=0:
        return {"_error": (r.stdout+r.stderr)[:2000], "_rc": r.returncode}
    try:
        d=json.loads(r.stdout)
    except Exception as e:
        return {"_parse_error": str(e), "_raw": r.stdout[:2000]}
    res=d.get("result",{})
    if isinstance(res, dict) and "content" in res:
        txt=res["content"][0].get("text","") if res["content"] else ""
        try: return json.loads(txt)
        except: return {"_text": txt, "_isError": res.get("isError")}
    if "entries" in d or "metadata_type" in d:
        return d
    return d

def list_all(path, recursive=True):
    entries=[]; pages=0; cursor=None
    while True:
        if cursor: args={"cursor": cursor}
        else: args={"path": path, "recursive": recursive, "max_results": 300}
        d=call("list_folder", args)
        if "_error" in d or "_text" in d:
            return entries, d
        entries.extend(d.get("entries",[])); pages+=1
        if not d.get("has_more"): break
        cursor=d.get("cursor")
        if not cursor: break
        if pages>30: break
    return entries, {"pages": pages, "total": len(entries)}

meta=call("get_file_metadata", {"path_or_file_id":"/Shadowpixel/sp-joe/NOW-WORKING.txt"})
print("meta:", json.dumps(meta)[:1500], flush=True)
outpath=os.path.join(BASE,"NOW-WORKING.txt")
dl=call("download", {"entries":["/Shadowpixel/sp-joe/NOW-WORKING.txt"]}, output=outpath)
print("download:", json.dumps(dl)[:800], flush=True)
content=""
if os.path.exists(outpath):
    content=open(outpath, encoding="utf-8", errors="replace").read()
print("NOW-WORKING content:", repr(content), flush=True)

joe, joeinfo = list_all("/Shadowpixel/sp-joe", True)
print("sp-joe:", joeinfo, flush=True)
media_top, mtinfo = list_all("/Shadowpixel/sp-media", False)
print("sp-media top:", mtinfo, [(e.get("name"), e.get("object_type")) for e in media_top], flush=True)
media_all=[]
for e in media_top:
    if e.get("object_type")=="folder":
        p=e.get("path","")
        p2=re.sub(r"^ns:\d+//","/",p)
        ents, info = list_all(p2, True)
        print(" media cat", p2, info, flush=True)
        media_all.extend(ents)
    else:
        media_all.append(e)

def clean(e):
    p=re.sub(r"^ns:\d+//","/",e.get("path",""))
    return {"name": e.get("name"), "path": p, "type": e.get("object_type"), "modified": e.get("modified_time"), "size": (e.get("file") or {}).get("size")}
joe_c=[clean(e) for e in joe]
media_c=[clean(e) for e in media_all]
joe_c.sort(key=lambda x: x["modified"] or "")
media_c.sort(key=lambda x: x["modified"] or "")
summary={"now_working_content": content, "now_working_download": dl, "now_working_meta": meta,
 "joe_newest": joe_c[-20:], "joe_count": len(joe_c),
 "media_newest": media_c[-20:], "media_count": len(media_c),
 "joe_all_answer": [x for x in joe_c if x["name"]=="answer.md"],
 "media_all_files": [x for x in media_c if x["type"]=="file"]}
json.dump(summary, open(os.path.join(BASE,"scan-summary.json"),"w"), indent=1)
print("JOE NEWEST:")
for x in joe_c[-10:]: print(x)
print("MEDIA NEWEST:")
for x in media_c[-10:]: print(x)
