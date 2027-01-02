#!/usr/bin/env python3
"""Page through dropbox list_folder and dump all entries to a JSON file.
Usage: list_all.py <path> <outfile> [recursive:true|false]
First call uses path; pagination uses cursor only (per connector contract).
"""
import json, subprocess, sys

path, outfile = sys.argv[1], sys.argv[2]
recursive = (sys.argv[3] != "false") if len(sys.argv) > 3 else True

entries = []
args = {"path": path, "recursive": recursive, "max_results": 600}
while True:
    out = subprocess.run(
        ["/opt/hatch/bin/dropbox", "call-tool", "--name", "list_folder",
         "--arguments-json", json.dumps(args)],
        capture_output=True, text=True)
    if out.returncode != 0:
        print("FAILED:", out.stdout, out.stderr, file=sys.stderr); sys.exit(1)
    resp = json.loads(out.stdout)
    # call-tool may wrap the payload; find the dict holding 'entries'
    def find_entries(o):
        if isinstance(o, dict):
            if "entries" in o: return o
            for v in o.values():
                r = find_entries(v)
                if r is not None: return r
        if isinstance(o, str):
            try: return find_entries(json.loads(o))
            except Exception: return None
        return None
    page = find_entries(resp)
    if page is None:
        print("No entries key in response:", json.dumps(resp)[:500], file=sys.stderr); sys.exit(1)
    entries.extend(page.get("entries", []))
    if not page.get("has_more"):
        break
    args = {"cursor": page["cursor"]}

json.dump(entries, open(outfile, "w"), indent=1)
print(f"{path}: {len(entries)} entries -> {outfile}")
