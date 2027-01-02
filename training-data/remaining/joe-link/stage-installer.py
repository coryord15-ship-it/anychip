import subprocess, os, json
KIT = r"D:\linux-boot-kit"
ISO = os.path.join(KIT, "ubuntu-24.04.5.1-desktop-amd64.iso")
DST = "F:\\"
SZ = r"C:\Program Files\7-Zip\7z.exe"
print("iso_exists", os.path.exists(ISO), "7z_exists", os.path.exists(SZ), "F_exists", os.path.exists(DST))
r = subprocess.run([SZ, "x", "-y", "-o" + DST, ISO], capture_output=True, text=True, timeout=3000)
print("7z rc", r.returncode)
print((r.stdout or "")[-600:])
print((r.stderr or "")[-400:])
import shutil
for f in ("user-data", "meta-data"):
    src = os.path.join(KIT, "autoinstall", f)
    shutil.copyfile(src, os.path.join(DST, f))
    print("seeded", f)
checks = {
    "bootx64": os.path.exists(r"F:\EFI\BOOT\BOOTX64.EFI"),
    "grubx64": os.path.exists(r"F:\EFI\BOOT\grubx64.efi"),
    "user_data": os.path.exists(r"F:\user-data"),
    "meta_data": os.path.exists(r"F:\meta-data"),
    "casper": os.path.exists(r"F:\casper"),
}
print(json.dumps(checks))
