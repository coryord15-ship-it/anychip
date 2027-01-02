import subprocess, json, sys
watermark = open("~/workspace/goals/10-000-in-30-days/hidden_files/mailbox-watermark.txt").read().strip()
print(f"WATERMARK={watermark}")
def list_folder(path, recursive):
    entries=[]
    args={"path": path, "recursive": recursive}
    cursor=None
    has_more=True
    first=True
    while has_more:
        if first:
            payload=args
            first=False
        else:
            payload={"cursor": cursor}
        cmd=["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json", json.dumps(payload)]
        out=subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode!=0:
            print(f"ERROR listing {path}: {out.stdout[:500]} {out.stderr[:500]}")
            break
        try:
            outer=json.loads(out.stdout)
        except Exception as e:
            print(f"parse outer fail {path}: {e} out={out.stdout[:1000]}")
            break
        # outer is {"ok":..., "result":{"content":[{"text":"..."}]}}
        inner_text=outer["result"]["content"][0]["text"]
        inner=json.loads(inner_text)
        entries.extend(inner.get("entries",[]))
        cursor=inner.get("cursor","")
        has_more=inner.get("has_more", False)
        # Some responses may not have has_more field; check cursor empty?
        if not has_more:
            break
    return entries

for folder, rec in [("/Shadowpixel/mailbox", False), ("/Shadowpixel/mailbox/to-joe", True), ("/Shadowpixel/mailbox/board", True)]:
    ents=list_folder(folder, rec)
    print(f"\n=== {folder} total entries: {len(ents)} ===")
    for e in ents:
        mt=e.get("modified_time","")
        if mt>watermark:
            print(f"NEW: {mt} {e.get('object_type')} {e.get('path_display') or e.get('path')} name={e.get('name')}")
    # also show max
    if ents:
        maxmt=max(e.get("modified_time","") for e in ents)
        print(f"max modified in {folder}: {maxmt}")

