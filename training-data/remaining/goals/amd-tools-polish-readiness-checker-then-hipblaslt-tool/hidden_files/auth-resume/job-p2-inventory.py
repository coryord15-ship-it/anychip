import os, subprocess
def du(p):
    r=subprocess.run(f"du -sb {p} 2>/dev/null | cut -f1", shell=True, capture_output=True, text=True)
    return int(r.stdout.strip() or 0)
for p in ["/mnt/nvme-stage/auth-work/phase2","/mnt/nvme-stage/auth-work/damaged","/mnt/nvme-stage/auth-models","/mnt/nvme-stage/auth-work"]:
    print(p, f"{du(p)/1e9:.2f} GB")
print("--- phase2 files >1GB ---")
for root,dirs,files in os.walk("/mnt/nvme-stage/auth-work/phase2"):
    for f in files:
        fp=os.path.join(root,f); s=os.path.getsize(fp)
        if s>1e9: print(fp, f"{s/1e9:.2f} GB")
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True, capture_output=True, text=True).stdout)
print("=== done ===")
