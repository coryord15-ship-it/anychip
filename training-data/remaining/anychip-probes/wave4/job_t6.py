import subprocess
def sh(cmd, t=120):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()
print(sh("grep -rn 'rotate_tensor' /mnt/nvme-stage/our-exl3 --include='*.py' | grep -v doors_lib | head"), flush=True)
print(sh("grep -n 'lib\\|CB\\s*=\\|import' /mnt/nvme-stage/our-exl3/doors/pair/shard7_body.py | head -30"), flush=True)
print(sh("ls /mnt/nvme-stage/our-exl3/step1b/"), flush=True)
print("T6 DONE", flush=True)
