import json, subprocess, sys, pathlib

OUT = pathlib.Path(__file__).parent

def call(args):
    r = subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder","--arguments-json",json.dumps(args)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[:500])
    outer = json.loads(r.stdout)
    if not outer.get("ok"):
        raise RuntimeError(str(outer)[:500])
    text = outer["result"]["content"][0]["text"]
    return json.loads(text)

def scan(root):
    entries = []
    args = {"path": root, "recursive": True, "max_results": 300}
    pages = 0
    while True:
        data = call(args)
        entries.extend(data.get("entries", []))
        pages += 1
        cur = data.get("cursor")
        # has_more may be present; continue while cursor and entries page full-ish
        if not cur or not data.get("has_more", False) and len(data.get("entries", [])) < 300:
            # If API omits has_more, try one more page only if last page was exactly 300
            if len(data.get("entries", [])) < 300:
                break
        if not data.get("has_more", True) and len(data.get("entries", [])) < 300:
            break
        args = {"cursor": cur}
        if pages > 40:
            break
    return entries, pages

for name, root in [("sp-joe","/Shadowpixel/sp-joe"),("sp-media","/Shadowpixel/sp-media")]:
    entries, pages = scan(root)
    files = [e for e in entries if e.get("object_type")=="file"]
    files_sorted = sorted(files, key=lambda e: e.get("modified_time",""))
    answers = [e for e in files if e.get("name")=="answer.md"]
    answers_sorted = sorted(answers, key=lambda e: e.get("modified_time",""))
    print(f"== {name}: total_entries={len(entries)} files={len(files)} answers={len(answers)} pages={pages}")
    print(f"   newest_file: {files_sorted[-1].get('modified_time')} {files_sorted[-1].get('path')}" if files_sorted else "   no files")
    for e in answers_sorted[-3:]:
        print(f"   answer: {e.get('modified_time')} {e.get('path')}")
    (OUT/f"{name}-entries.json").write_text(json.dumps(entries))
print("done")
