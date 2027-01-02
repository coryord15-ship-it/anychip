import os, shutil
mp = "/mnt/nvme-stage"
print("=== /mnt/nvme-stage (PROJECT volume) ===", flush=True)
try:
    entries = sorted(os.listdir(mp))
    print(f"readable, {len(entries)} entries: {entries[:25]}", flush=True)
except Exception as e:
    print("listdir FAILED:", e, flush=True)
try:
    u = shutil.disk_usage(mp)
    print(f"free: {u.free/1e9:.1f} GB of {u.total/1e9:.1f} GB", flush=True)
except Exception as e:
    print("disk_usage FAILED:", e, flush=True)
print("=== DONE ===", flush=True)
