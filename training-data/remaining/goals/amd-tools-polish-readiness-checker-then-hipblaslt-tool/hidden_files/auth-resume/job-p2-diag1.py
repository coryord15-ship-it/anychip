import os, glob, subprocess
for f in sorted(glob.glob("/mnt/nvme-stage/auth-work/phase2/*B8-X1*")):
    print(f, os.path.getsize(f))
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True, capture_output=True, text=True).stdout)
print(subprocess.run("journalctl --user -u joe-link --since '2026-12-13 15:00' --no-pager 2>/dev/null | tail -20; systemctl --user status systemd-oomd --no-pager 2>/dev/null | head -5; journalctl -u systemd-oomd --since '2026-12-13 14:30' --no-pager 2>/dev/null | tail -10", shell=True, capture_output=True, text=True).stdout[-3000:])
print("=== done ===")
