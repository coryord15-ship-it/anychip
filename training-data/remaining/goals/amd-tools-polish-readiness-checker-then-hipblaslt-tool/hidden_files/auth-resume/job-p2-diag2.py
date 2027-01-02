import os, glob, subprocess
for f in sorted(glob.glob("/mnt/nvme-stage/auth-work/phase2/*splitmix*")):
    print(f, os.path.getsize(f))
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True, capture_output=True, text=True).stdout)
print(subprocess.run("journalctl --user -u joe-link --since '2026-12-13 17:50' --no-pager 2>/dev/null | grep -i 'oom\\|killed' | tail -5", shell=True, capture_output=True, text=True).stdout)
print("=== done ===")
