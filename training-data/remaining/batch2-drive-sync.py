#!/usr/bin/env python3
"""Batch-2 Drive sync: verify/repair cards + research notes against local copies."""
import json, os, subprocess, sys
from collections import defaultdict

CLI = "/opt/hatch/bin/hatch_gws_cli"
SETS = [
    ("~/workspace/queue-storm-batch2-20261020", "1R2OsVVP54dc0ly_LRmHqWIvN941xlyOG", "cards"),
    ("~/workspace/storm-research-batch2-20261019", "1xE0pBE20QfvbxRHo25wC_RTwAsZpU74c", "notes"),
]

def run(args):
    p = subprocess.run([CLI] + args, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

def list_folder(folder_id):
    files, token = [], None
    while True:
        params = {"q": f"'{folder_id}' in parents and trashed=false",
                  "pageSize": 200, "fields": "files(id,name,size),nextPageToken"}
        if token:
            params["pageToken"] = token
        rc, out, err = run(["drive", "files", "list", "--params", json.dumps(params)])
        if rc != 0:
            print(f"LIST FAILED rc={rc} out={out[:300]} err={err[:300]}")
            sys.exit(2)
        d = json.loads(out)
        files.extend(d.get("files", []))
        token = d.get("nextPageToken")
        if not token:
            break
    return files

def main():
    report = {}
    for local_dir, folder_id, label in SETS:
        local = {f: os.path.getsize(os.path.join(local_dir, f))
                 for f in sorted(os.listdir(local_dir)) if f.endswith(".md")}
        remote = list_folder(folder_id)
        by_name = defaultdict(list)
        for rf in remote:
            by_name[rf["name"]].append(rf)
        stats = {"ok": 0, "uploaded": 0, "updated": 0, "dupes": [], "problems": []}
        for name, lsize in local.items():
            matches = by_name.get(name, [])
            if len(matches) > 1:
                stats["dupes"].append(name)
            if len(matches) == 1 and int(matches[0]["size"]) == lsize:
                stats["ok"] += 1
                continue
            path = os.path.join(local_dir, name)
            if len(matches) == 0:
                rc, out, err = run(["drive", "+upload", path, "--parent", folder_id])
                if rc == 0:
                    stats["uploaded"] += 1
                else:
                    stats["problems"].append((name, f"upload rc={rc} {out[:200]} {err[:200]}"))
            else:
                fid = matches[0]["id"]
                rc, out, err = run(["drive", "files", "update", "--params",
                                    json.dumps({"fileId": fid}), "--upload", path])
                if rc == 0:
                    stats["updated"] += 1
                else:
                    stats["problems"].append((name, f"update rc={rc} {out[:200]} {err[:200]}"))
        # Final verification pass
        remote2 = list_folder(folder_id)
        by2 = defaultdict(list)
        for rf in remote2:
            by2[rf["name"]].append(rf)
        verified, bad = 0, []
        for name, lsize in local.items():
            m = by2.get(name, [])
            if len(m) == 1 and int(m[0]["size"]) == lsize:
                verified += 1
            else:
                bad.append((name, len(m), [int(x["size"]) for x in m], lsize))
        report[label] = {"total": len(local), "verified": verified, "bad": bad, **stats}
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
