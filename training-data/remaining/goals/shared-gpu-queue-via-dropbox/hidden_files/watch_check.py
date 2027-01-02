import json, subprocess, sys

CLI = "/opt/hatch/bin/dropbox"

def call(args):
    r = subprocess.run([CLI, "call-tool", "--name", "list_folder", "--arguments-json", json.dumps(args)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"list_folder {args} failed rc={r.returncode}: {r.stdout[:500]} {r.stderr[:500]}")
    # CLI output may be JSON envelope; try parse whole stdout
    try:
        d = json.loads(r.stdout)
    except Exception:
        # find first { 
        i = r.stdout.find("{")
        d = json.loads(r.stdout[i:])
    # unwrap if nested result/content?
    if isinstance(d, dict) and "entries" not in d:
        res = d.get("result") if isinstance(d.get("result"), dict) else {}
        sc = res.get("structuredContent") if isinstance(res, dict) else None
        if isinstance(sc, dict) and "entries" in sc:
            d = sc
        else:
            for k in ("result","data","output"):
                if k in d and isinstance(d[k], dict) and "entries" in d[k]:
                    d = d[k]; break
            else:
                raise RuntimeError(f"unexpected response keys {list(d.keys())}: {r.stdout[:800]}")
    return d

def list_all(path, recursive=True):
    entries=[]
    resp = call({"path": path, "recursive": recursive, "max_results": 300})
    entries.extend(resp.get("entries") or [])
    while resp.get("has_more"):
        cursor = resp.get("cursor")
        if not cursor:
            break
        resp = call({"cursor": cursor})
        entries.extend(resp.get("entries") or [])
    return entries

def summarize(label, entries):
    files=[e for e in entries if e and e.get("object_type")=="file"]
    newest=None
    for e in files:
        mt=e.get("modified_time") or ""
        if newest is None or mt>newest.get("modified_time",""):
            newest=e
    print(f"{label}: total={len(entries)} files={len(files)} newest={newest.get('modified_time') if newest else None} path={newest.get('path') if newest else None} name={newest.get('name') if newest else None}")
    return files, newest

all_files=[]
results={}

# sp-joe recursive
try:
    e=list_all("/Shadowpixel/sp-joe", True)
    f,n=summarize("sp-joe", e)
    all_files+=f; results["sp-joe"]={"total":len(e),"files":len(f),"newest":n}
except Exception as ex:
    print(f"sp-joe ERROR: {ex}"); results["sp-joe"]={"error":str(ex)}

# sp-media top-level
try:
    top=call({"path":"/Shadowpixel/sp-media","recursive":False,"max_results":300})
    top_entries=top.get("entries") or []
    print("sp-media top-level:")
    for e in top_entries:
        print(f"  {e.get('object_type')} {e.get('path_display') or e.get('path')} name={e.get('name')}")
    cats=[e for e in top_entries if e.get("object_type") in ("folder","mount")]
    results["sp-media-top"]=[e.get("path_display") or e.get("name") for e in top_entries]
    for cat in cats:
        # Use path_display if available else ns path
        p = cat.get("path_display") or cat.get("path")
        label=f"sp-media/{cat.get('name')}"
        try:
            e2=list_all(p, True)
            f2,n2=summarize(label, e2)
            all_files+=f2; results[label]={"total":len(e2),"files":len(f2),"newest":n2}
        except Exception as ex:
            print(f"{label} ERROR: {ex}"); results[label]={"error":str(ex)}
except Exception as ex:
    print(f"sp-media ERROR: {ex}"); results["sp-media"]={"error":str(ex)}

# overall newest
newest=None
for e in all_files:
    mt=e.get("modified_time") or ""
    if newest is None or mt>(newest.get("modified_time") or ""):
        newest=e
print("OVERALL_NEWEST:", json.dumps(newest))
# files after previous newest dropbox time 2026-10-16T03:37:19Z
cutoff="2026-10-16T03:37:19Z"
newer=[e for e in all_files if (e.get("modified_time") or "")>cutoff]
newer_sorted=sorted(newer, key=lambda x: x.get("modified_time") or "")
print(f"NEWER_THAN_{cutoff}: count={len(newer_sorted)}")
for e in newer_sorted:
    print(f"  {e.get('modified_time')} {e.get('path')}")
# dump results to workspace file (stable, not /tmp)
with open("~/workspace/goals/shared-gpu-queue-via-dropbox/hidden_files/watch_check_result.json","w") as fh:
    json.dump({"overall_newest":newest,"newer_than_cutoff":newer_sorted,"results":results}, fh, indent=2)
