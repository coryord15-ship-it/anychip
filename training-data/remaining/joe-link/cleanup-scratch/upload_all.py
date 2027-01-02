#!/usr/bin/env python3
"""Upload keeper material to Google Drive folder 'Joe Link archive 2026-12-22'.
- log bundle tar -> archive root
- staging/<jobid>/* -> new Drive subfolder per job
- staging/loose/* -> archive root
Logs upload_manifest.csv (local_path, drive_name, drive_id, webViewLink, size).
"""
import csv, json, os, subprocess, sys

BASE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = "1uqfwAKrXfZRM6HxWXf07eid0v5WmW5lq"
CLI = "/opt/hatch/bin/hatch_gws_cli"

def run(args):
    out = subprocess.run([CLI] + args, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{args[:3]} failed: {out.stdout} {out.stderr}")
    return json.loads(out.stdout)

def make_folder(name, parent):
    r = run(["drive", "files", "create", "--params", '{"ignoreDefaultVisibility":true}',
             "--json", json.dumps({"name": name, "mimeType": "application/vnd.google-apps.folder",
                                   "parents": [parent]})])
    return r["id"]

def upload(local, parent, name):
    r = run(["drive", "+upload", local, "--parent", parent, "--name", name])
    fid = r.get("id") or r.get("file", {}).get("id")
    link = r.get("webViewLink")
    if not link and fid:
        g = run(["drive", "files", "get", "--params",
                 json.dumps({"fileId": fid, "fields": "id,name,size,webViewLink"})])
        link = g.get("webViewLink")
    return fid, link

rows = []
def do_upload(local, parent, name):
    size = os.path.getsize(local)
    fid, link = upload(local, parent, name)
    rows.append([local, name, fid, link, size])
    print(f"uploaded {name} ({size:,} B) -> {fid}", flush=True)

tar = os.path.join(BASE, "joe-link-job-logs-2026-11-28_to_2026-12-20.tar.gz")
do_upload(tar, ARCHIVE, os.path.basename(tar))

staging = os.path.join(BASE, "staging")
for entry in sorted(os.listdir(staging)):
    full = os.path.join(staging, entry)
    if entry == "loose":
        for fn in sorted(os.listdir(full)):
            do_upload(os.path.join(full, fn), ARCHIVE, fn)
    else:
        sub = make_folder(entry, ARCHIVE)
        print(f"subfolder {entry} -> {sub}", flush=True)
        for fn in sorted(os.listdir(full)):
            do_upload(os.path.join(full, fn), sub, fn)

with open(os.path.join(BASE, "upload_manifest.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["local_path", "drive_name", "drive_id", "webViewLink", "size"])
    w.writerows(rows)
print(f"done: {len(rows)} uploads")
