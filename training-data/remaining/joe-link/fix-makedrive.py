import hashlib, os, shutil, time, json
want = "7f9531bd279b137631276302ac9edcbd0a413ed3964f5e93a5678c18522e0f26"
src = r"D:\Dropbox\Dropbox\joe-link\linux-boot-kit\make-drive.ps1"
dst = r"D:\linux-boot-kit\make-drive.ps1"
def h(p):
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except Exception:
        return None
got = None
for i in range(24):
    if h(src) == want:
        got = "synced"
        break
    time.sleep(5)
if got:
    shutil.copyfile(src, dst)
print(json.dumps({"dropbox_copy_matches": h(src) == want, "d_drive_copy_matches": h(dst) == want, "dst_size": os.path.getsize(dst) if os.path.exists(dst) else None}))
