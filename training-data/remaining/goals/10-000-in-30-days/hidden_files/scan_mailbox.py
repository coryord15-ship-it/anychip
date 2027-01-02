import subprocess, json, sys
def list_folder(args):
    cmd = ["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json", json.dumps(args)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode!=0:
        print(f"ERR {args} rc={out.returncode} {out.stderr[:500]} {out.stdout[:500]}", file=sys.stderr)
        return None
    # stdout is wrapper json? Actually exec wrapper? No direct run: stdout is the tool result json
    try:
        outer = json.loads(out.stdout)
    except Exception as e:
        print(f"parse outer fail {e} {out.stdout[:500]}", file=sys.stderr); return None
    # structure: {"ok":true,"result":{"content":[{"text":"{...}"}]}}
    try:
        text = outer["result"]["content"][0]["text"]
        inner = json.loads(text)
        return inner
    except Exception as e:
        print(f"parse inner fail {e} {out.stdout[:1000]}", file=sys.stderr); return None

def scan(path, recursive):
    entries=[]
    inner = list_folder({"path": path, "recursive": recursive})
    if inner is None: return entries
    entries.extend(inner.get("entries",[]))
    cursor = inner.get("cursor","")
    has_more = inner.get("has_more", False)
    # The API in this wrapper: has_more may be missing; check cursor handling per task: when has_more true call with cursor
    # Also try loop if has_more
    while has_more:
        inner2 = list_folder({"cursor": cursor})
        if inner2 is None: break
        entries.extend(inner2.get("entries",[]))
        cursor = inner2.get("cursor","")
        has_more = inner2.get("has_more", False)
    return entries

watermark="2026-11-24T13:07:37Z"
for path, rec in [("/Shadowpixel/mailbox", False), ("/Shadowpixel/mailbox/to-joe", True), ("/Shadowpixel/mailbox/board", True)]:
    ents = scan(path, rec)
    print(f"=== {path} total={len(ents)}")
    for e in ents:
        mt = e.get("modified_time","")
        if mt > watermark and e.get("object_type")=="file":
            print(f"NEW {mt} {e.get('path_display')} size={e.get('file',{}).get('size')}")
    # also show newest 5 overall
    files=[e for e in ents if e.get("object_type")=="file"]
    files.sort(key=lambda x: x.get("modified_time",""), reverse=True)
    for e in files[:5]:
        print(f"  recent {e.get('modified_time')} {e.get('path_display')}")
