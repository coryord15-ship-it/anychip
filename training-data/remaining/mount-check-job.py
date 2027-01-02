import os, shutil, subprocess

print("=== MOUNT TABLE (win-c / win-project) ===", flush=True)
mounts = {}
try:
    with open("/proc/mounts") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and parts[1] in ("/mnt/win-c", "/mnt/win-project"):
                mounts[parts[1]] = (parts[0], parts[2])
except Exception as e:
    print("mounts read error:", e, flush=True)
for mp in ("/mnt/win-c", "/mnt/win-project"):
    if mp in mounts:
        print(f"{mp}: MOUNTED src={mounts[mp][0]} fs={mounts[mp][1]}", flush=True)
    else:
        print(f"{mp}: NOT in /proc/mounts", flush=True)

for mp in ("/mnt/win-c", "/mnt/win-project"):
    print(f"=== TOP LEVEL {mp} ===", flush=True)
    if mp in mounts:
        try:
            entries = sorted(os.listdir(mp))
            print(f"{mp} readable, {len(entries)} entries: {entries[:25]}", flush=True)
        except Exception as e:
            print(f"{mp} listdir FAILED: {e}", flush=True)
        if mp == "/mnt/win-c":
            print("win-c ~ exists:", os.path.isdir("~"), flush=True)
        try:
            u = shutil.disk_usage(mp)
            print(f"{mp} free: {u.free/1e9:.1f} GB of {u.total/1e9:.1f} GB", flush=True)
        except Exception as e:
            print(f"{mp} disk_usage FAILED: {e}", flush=True)
    else:
        try:
            entries = os.listdir(mp)
            print(f"{mp} dir exists but unmounted; contents: {entries}", flush=True)
        except Exception as e:
            print(f"{mp} cannot list (unmounted): {e}", flush=True)

print("=== LSBLK -f ===", flush=True)
try:
    out = subprocess.run(["lsblk", "-f", "-o", "NAME,FSTYPE,LABEL,SIZE,MOUNTPOINT"],
                         capture_output=True, text=True, timeout=30)
    print(out.stdout, flush=True)
    if out.stderr:
        print("lsblk stderr:", out.stderr, flush=True)
except Exception as e:
    print("lsblk FAILED:", e, flush=True)
print("=== DONE ===", flush=True)
