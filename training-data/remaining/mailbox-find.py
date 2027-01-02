import json, subprocess

def call(args):
    r = subprocess.run(["/opt/hatch/bin/dropbox","call-tool","--name","list_folder",
                        "--arguments-json", json.dumps(args)],
                       capture_output=True, text=True, timeout=120)
    out = json.loads(r.stdout)
    return json.loads(out["result"]["content"][0]["text"])

def list_all(path, recursive):
    entries, args = [], {"path": path, "recursive": recursive}
    while True:
        res = call(args)
        entries.extend(res.get("entries", []))
        if not res.get("has_more"): break
        args = {"cursor": res["cursor"]}
    return entries

for path, rec in [("/Shadowpixel/mailbox", False),
                  ("/Shadowpixel/mailbox/to-joe", True),
                  ("/Shadowpixel/mailbox/board", True)]:
    for e in list_all(path, rec):
        name = e.get("name","")
        if name.startswith("20261124T042208Z"):
            print(json.dumps(e, indent=1))
