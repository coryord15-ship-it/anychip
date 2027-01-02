#!/usr/bin/env python3
"""Download keeper material from Dropbox job folders (by file_id), verify sizes.
- Every candidate job folder (<=20261220): output.txt + meta.json -> bundle/<jobid>/
- Artifact-bearing folders: ALL files -> staging/<jobid>/
- Two loose zips not present locally -> staging/loose/
Writes download_manifest.csv and download_failures.txt in this folder.
"""
import csv, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
jl = json.load(open(os.path.join(BASE, "joelink.json")))
cands = set(open(os.path.join(BASE, "cand_ids.txt")).read().split())
cls = json.load(open(os.path.join(BASE, "classify_contents.json")))
art_jobs = set(cls["art"].keys())
LOOSE = {"syophyte-inc8-frames.zip", "syophyte-inc9-frames.zip"}

def norm(p):
    return re.sub(r"^ns:\d+//", "/", p)

tasks = []  # (file_id, dropbox_path, local_path, size, kind)
for e in jl:
    if e.get("object_type") != "file":
        continue
    p = norm(e.get("path", ""))
    parts = p.split("/")
    fid, size, name = e.get("file_id"), e.get("file", {}).get("size", 0), e["name"]
    if len(parts) > 3 and parts[2] == "jobs" and parts[3] in cands:
        jid = parts[3]
        if jid in art_jobs:
            tasks.append((fid, p, os.path.join(BASE, "staging", jid, name), size, "artifact-folder"))
        elif name in ("output.txt", "meta.json"):
            tasks.append((fid, p, os.path.join(BASE, "bundle", jid, name), size, "log-bundle"))
    elif len(parts) == 3 and parts[2] == "joe-link" and name in LOOSE:
        tasks.append((fid, p, os.path.join(BASE, "staging", "loose", name), size, "loose-zip"))

print(f"{len(tasks)} files to download")
def fetch(t):
    fid, p, local, size, kind = t
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if os.path.exists(local) and os.path.getsize(local) == size:
        return (p, local, size, kind, "cached")
    out = subprocess.run(
        ["/opt/hatch/bin/dropbox", "call-tool", "--name", "download",
         "--arguments-json", json.dumps({"path": fid}), "--output", local],
        capture_output=True, text=True)
    if out.returncode != 0:
        return (p, local, size, kind, "FAIL: " + (out.stderr or out.stdout)[:200])
    got = os.path.getsize(local) if os.path.exists(local) else -1
    return (p, local, size, kind, "ok" if got == size else f"SIZE-MISMATCH got {got}")

results = []
with ThreadPoolExecutor(max_workers=10) as ex:
    for i, r in enumerate(ex.map(fetch, tasks)):
        results.append(r)
        if i % 200 == 0:
            print(f"  {i}/{len(tasks)}", flush=True)

with open(os.path.join(BASE, "download_manifest.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dropbox_path", "local_path", "size", "kind", "status"])
    w.writerows(results)
fails = [r for r in results if r[4] not in ("ok", "cached")]
with open(os.path.join(BASE, "download_failures.txt"), "w") as f:
    for r in fails:
        f.write(str(r) + "\n")
print(f"done: {len(results)} files, {len(fails)} failures")
