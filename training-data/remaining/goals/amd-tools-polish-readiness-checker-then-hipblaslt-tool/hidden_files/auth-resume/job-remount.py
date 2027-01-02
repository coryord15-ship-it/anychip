import subprocess

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== remount nvme-stage ===")
print(sh("sudo -n mount -t ntfs3 -o rw /dev/nvme1n1p2 /mnt/nvme-stage 2>&1; echo rc=$?"))
print(sh("ls /mnt/nvme-stage/ 2>&1"))
print("=== auth-work ===")
print(sh("ls -la /mnt/nvme-stage/auth-work/ 2>&1"))
print("=== auth-models ===")
print(sh("ls -la /mnt/nvme-stage/auth-models/ 2>&1"))
print("=== damaged ===")
print(sh("ls /mnt/nvme-stage/auth-work/damaged/ 2>&1; echo ---; ls /mnt/nvme-stage/auth-work/damaged/small-fp16/ 2>&1; echo ---; ls /mnt/nvme-stage/auth-work/damaged/small/ 2>&1 | head"))
print("=== results ===")
print(sh("ls -la /mnt/nvme-stage/auth-work/results/ 2>&1"))
print("=== libs ===")
print(sh("ls /mnt/nvme-stage/auth-work/libs* -d 2>&1; ls /mnt/nvme-stage/auth-work/ | head -30"))
print("=== done ===")
