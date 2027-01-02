import subprocess
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180).stdout.strip()
    except Exception as e:
        return f"ERR {e}"
print("== mounts ==", flush=True)
print(sh("mount | grep -E 'ntfs|fuseblk' "), flush=True)
print(sh("ls /mnt/"), flush=True)
print("== model dirs ==", flush=True)
print(sh("for d in /mnt/*/; do echo \"-- $d\"; ls \"$d\" 2>/dev/null | head -8; done"), flush=True)
print(sh("find /mnt -maxdepth 5 -iname '*glimmer*' -o -maxdepth 5 -iname '*Qwen4*' 2>/dev/null | head -10"), flush=True)
print("RECON3 DONE", flush=True)
