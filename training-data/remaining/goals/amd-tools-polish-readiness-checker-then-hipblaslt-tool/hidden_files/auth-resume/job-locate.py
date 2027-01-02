import subprocess

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== mounts ===")
print(sh("mount | grep -iE 'nvme|ntfs' ; ls /mnt/"))
print("=== find auth-work ===")
print(sh("find /mnt ~ -maxdepth 4 -name 'auth-work' -o -maxdepth 4 -name 'auth-models' 2>/dev/null"))
print("=== nvme-stage ===")
print(sh("ls -la /mnt/nvme-stage/ 2>&1 | head -20"))
print("=== df ===")
print(sh("df -h | grep -iE 'nvme|Filesystem'"))
print("=== done ===")
