import subprocess, os, time
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
FNAME = "Qwen3-30B-A3B-Instruct-2507-Q5_K_M.gguf"
URL = f"https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/{FNAME}"
NVME_DIR = "~/.lmstudio/models/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF"
FALLBACK_DIR = "~/models/qwen3-30b-a3b-instruct-2507"
remounted = False
target = None
rc, mnt = run("mount | grep ' /mnt/win-c '")
print("MOUNT_BEFORE: " + mnt[:160], flush=True)
if " ro" in mnt or "(ro," in mnt or "ro," in mnt:
    rc, out = run("sudo -n mount -o remount,rw /mnt/win-c 2>&1")
    print("REMOUNT_RW rc=%d %s" % (rc, out[:160]), flush=True)
    if rc == 0: remounted = True
rc, mnt2 = run("mount | grep ' /mnt/win-c '")
print("MOUNT_NOW: " + mnt2[:160], flush=True)
run(f"mkdir -p '{NVME_DIR}'")
rc, tw = run(f"touch '{NVME_DIR}/.joe-write-test' && rm '{NVME_DIR}/.joe-write-test' && echo WRITE_OK")
if "WRITE_OK" in tw:
    target = NVME_DIR; print("TARGET=NVME", flush=True)
else:
    print("NVME_WRITE_FAILED: " + tw[:200], flush=True)
    run(f"mkdir -p {FALLBACK_DIR}"); target = FALLBACK_DIR
    print("TARGET=LINUX_SSD_FALLBACK", flush=True)
DEST = f"{target}/{FNAME}"
rc, df = run(f"df -h '{target}' | tail -1")
print("DISK: " + df, flush=True)
_, have = run(f"stat -c %s '{DEST}' 2>/dev/null")
print("EXISTING_BYTES: " + (have if have else "0"), flush=True)
p = subprocess.Popen(["curl", "-L", "-C", "-", "--retry", "3", "-o", DEST, URL],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
last = 0; stall = 0
while p.poll() is None:
    time.sleep(30)
    _, sz = run(f"stat -c %s '{DEST}' 2>/dev/null")
    n = int(sz) if sz.isdigit() else 0
    print(f"DL_PROGRESS {n/1e9:.2f} GB", flush=True)
    if n == last: stall += 1
    else: stall = 0
    last = n
    if stall >= 10:
        print("DL_STALLED killing", flush=True); p.kill(); break
print("CURL_RC:", p.wait(), flush=True)
_, sz = run(f"stat -c %s '{DEST}'")
print("FINAL_BYTES: " + sz, flush=True)
rc, magic = run(f"head -c 4 '{DEST}'")
print("MAGIC: " + magic, flush=True)
print("DEST_PATH: " + DEST, flush=True)
if remounted:
    rc, out = run("sudo -n mount -o remount,ro /mnt/win-c 2>&1")
    print("REMOUNT_RO_BACK rc=%d %s" % (rc, out[:120]), flush=True)
print("DONE_DOWNLOAD" if magic == "GGUF" else "DOWNLOAD_SUSPECT", flush=True)
