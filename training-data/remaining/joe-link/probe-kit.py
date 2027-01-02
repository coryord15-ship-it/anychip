import os, json
base = r"D:\Dropbox\Dropbox\joe-link\linux-boot-kit"
out = {"exists": os.path.exists(base), "files": 0, "key": {}}
if out["exists"]:
    for root, dirs, fs in os.walk(base):
        out["files"] += len(fs)
    for rel in ["README.md", "make-drive.ps1", r"autoinstall\user-data", r"bootstrap\run-once.sh", r"agent\joe-link-linux.py"]:
        p = os.path.join(base, rel)
        out["key"][rel] = os.path.getsize(p) if os.path.exists(p) else None
print(json.dumps(out, indent=1))
