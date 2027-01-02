import subprocess, os, re
def run(cmd, timeout=90):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"
rc, out = run("lsblk -b -o NAME,LABEL,FSTYPE,SIZE,MOUNTPOINT -P")
print("LSBLK_FULL:\n" + out[:1400], flush=True)
cands = []
for line in out.split("\n"):
    d = dict(re.findall(r'(\w+)="([^"]*)"', line))
    if d.get("FSTYPE") == "ntfs" and d.get("NAME","").startswith("nvme") and d.get("LABEL") != "PROJECT" and not d.get("MOUNTPOINT"):
        cands.append((d["NAME"], d.get("LABEL",""), int(d.get("SIZE","0"))))
cands.sort(key=lambda x: -x[2])
print("CANDIDATES: " + str(cands), flush=True)
mounted = False
for name, label, size in cands:
    rc, out = run(f"sudo -n mount -t ntfs3 -o ro /dev/{name} /mnt/win-c 2>&1")
    print(f"MOUNT_TRY /dev/{name} ({label}, {size/1e9:.0f} GB) rc={rc} {out[:140]}", flush=True)
    if rc != 0: continue
    rc, chk = run("ls ~/.lmstudio/models 2>&1 | head -3")
    print("CHECK: " + chk.replace("\n"," | ")[:220], flush=True)
    if "lmstudio" not in chk and "No such" not in chk or "gpt-oss" in chk or "unsloth" in chk:
        mounted = True
    rc2, st = run(f"stat -c '%s' '{MODEL}' 2>&1")
    print("MODEL_STAT: " + st[:160], flush=True)
    if st.strip().isdigit():
        mounted = True; print("MOUNTED_OK dev=" + name, flush=True); break
    run("sudo -n umount /mnt/win-c")
    print("WRONG_DRIVE unmounted " + name, flush=True)
print("DONE_REMOUNT" if mounted else "REMOUNT_FAILED", flush=True)
