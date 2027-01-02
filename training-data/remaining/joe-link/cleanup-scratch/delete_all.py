#!/usr/bin/env python3
"""Delete from Dropbox, in batches, with async polling:
- all candidate job folders (id-date <= 20261220), by folder file_id
- the 12 loose syophyte-*.zip archives at /joe-link root (10 verified local
  duplicates; inc8/inc9 moved to Google Drive and verified there)
Writes deleted_manifest.csv (path, size, kind).
"""
import csv, json, os, re, subprocess, sys, time

BASE = os.path.dirname(os.path.abspath(__file__))
jl = json.load(open(os.path.join(BASE, "joelink.json")))
cands = set(open(os.path.join(BASE, "cand_ids.txt")).read().split())
sizes = {k: v[0] for k, v in json.load(open(os.path.join(BASE, "job_sizes.json"))).items()}
LOOSE = {"syophyte-elf1.zip", "syophyte-inc2-frames.zip", "syophyte-inc3-frames.zip",
         "syophyte-inc4-frames.zip", "syophyte-inc5-frames.zip", "syophyte-inc6-frames.zip",
         "syophyte-inc7-src.zip", "syophyte-inc8-frames.zip", "syophyte-inc9-frames.zip",
         "syophyte-stage15-frames.zip", "syophyte-stage15-frames2.zip", "syophyte-warp1.zip"}

def norm(p):
    return re.sub(r"^ns:\d+//", "/", p)

targets = []  # (file_id, path, size, kind)
for e in jl:
    p = norm(e.get("path", ""))
    parts = p.split("/")
    if e.get("object_type") == "folder" and len(parts) == 4 and parts[2] == "jobs" and parts[3] in cands:
        targets.append((e["file_id"], p, sizes.get(parts[3], 0), "job-folder"))
    elif e.get("object_type") == "file" and len(parts) == 3 and parts[1] == "joe-link" and e["name"] in LOOSE:
        targets.append((e["file_id"], p, e.get("file", {}).get("size", 0), "loose-zip"))
print(f"{len(targets)} delete targets, {sum(t[2] for t in targets):,} bytes")

def call(name, args):
    out = subprocess.run(["/opt/hatch/bin/dropbox", "call-tool", "--name", name,
                          "--arguments-json", json.dumps(args)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{name} failed: {out.stdout} {out.stderr}")
    return json.loads(out.stdout)

def find_key(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = find_key(v, key)
            if r is not None:
                return r
    if isinstance(o, str):
        try:
            return find_key(json.loads(o), key)
        except Exception:
            return None
    return None

done = []
BATCH = 250
for i in range(0, len(targets), BATCH):
    batch = targets[i:i + BATCH]
    resp = call("delete", {"entries": [{"source_path": t[0]} for t in batch]})
    op = find_key(resp, "operation_id")
    status = find_key(resp, "status")
    tries = 0
    while op and status == "in_progress" and tries < 40:
        time.sleep(5)
        resp = call("check_job_status", {"operation_id": op, "wait_ms": 10000})
        status = find_key(resp, "status")
        tries += 1
    print(f"batch {i // BATCH + 1}: {len(batch)} entries, status={status}", flush=True)
    if status not in ("completed", None):
        print("BATCH NOT COMPLETED — stopping. Response:", json.dumps(resp)[:800])
        sys.exit(1)
    done.extend(batch)

with open(os.path.join(BASE, "deleted_manifest.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dropbox_path", "size", "kind"])
    for t in done:
        w.writerow([t[1], t[2], t[3]])
print(f"deleted {len(done)} targets, {sum(t[2] for t in done):,} bytes")
