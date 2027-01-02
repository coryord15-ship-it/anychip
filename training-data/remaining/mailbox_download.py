import subprocess, json, os, sys
with open(os.path.expanduser("~/workspace/mailbox-in/new-items.json")) as f:
    items=json.load(f)
for it in items:
    lane=it["lane"]; rel=it["rel"]; path=it["path"]
    # local dest: for root, ~/workspace/mailbox-in/<name>; for tojoe preserve rel dirs
    if lane=="root":
        local=os.path.expanduser(f"~/workspace/mailbox-in/{rel}")
    else:
        local=os.path.expanduser(f"~/workspace/mailbox-in/{rel}")
    os.makedirs(os.path.dirname(local), exist_ok=True)
    # dropbox download: arguments entries [path]
    # CLI: /opt/hatch/bin/dropbox call-tool --name download --arguments-json '{"entries":["/Shadowpixel/..."]}' --output <local>
    try:
        out=subprocess.check_output(["/opt/hatch/bin/dropbox","call-tool","--name","download","--arguments-json", json.dumps({"entries":[path]}), "--output", local], stderr=subprocess.STDOUT).decode()
        print(rel, "OK", out[:500])
    except subprocess.CalledProcessError as e:
        print(rel, "FAIL", e.output.decode()[:1000])
        # retry once per instruction step 6
        try:
            out=subprocess.check_output(["/opt/hatch/bin/dropbox","call-tool","--name","download","--arguments-json", json.dumps({"entries":[path]}), "--output", local], stderr=subprocess.STDOUT).decode()
            print(rel, "RETRY OK", out[:500])
        except Exception as e2:
            print(rel, "RETRY FAIL", e2)
