import os, subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr).strip()
print(sh("ls ~/wave4-llama/ | head -30"), flush=True)
print(sh("find ~/wave4-llama -maxdepth 3 -name CMakeLists.txt 2>/dev/null | head; "
         "find ~ -maxdepth 2 -iname '*llama*' -type d 2>/dev/null | head"), flush=True)
print("RECON DONE", flush=True)
