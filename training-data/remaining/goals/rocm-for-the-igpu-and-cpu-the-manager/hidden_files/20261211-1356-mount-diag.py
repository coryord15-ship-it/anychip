import subprocess, os
def run(cmd, timeout=60):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"
rc, out = run("mount | grep -E 'win-c|win-project|/mnt/win' ")
print("MOUNTS: " + (out if out else "(no win mounts)"), flush=True)
rc, out = run("grep -v '^#' /etc/fstab | grep -v '^$'")
print("FSTAB:\n" + out[:700], flush=True)
rc, out = run("ls /mnt/win-c/ 2>&1 | head -5")
print("LS_WINC: " + out.replace("\n"," | "), flush=True)
rc, out = run("lsblk -o NAME,LABEL,FSTYPE,SIZE,MOUNTPOINT 2>/dev/null | head -25")
print("LSBLK:\n" + out[:900], flush=True)
rc, out = run(f"stat -c '%n %s' '{MODEL}' 2>&1")
print("MODEL_STAT: " + out[:220], flush=True)
print("DONE_MOUNT_DIAG", flush=True)
