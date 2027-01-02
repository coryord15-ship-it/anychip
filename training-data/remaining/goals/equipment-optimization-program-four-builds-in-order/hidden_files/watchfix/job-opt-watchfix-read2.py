import os, glob, subprocess, time
base = "~/joe-link/jobs/20261214-101949-opt-watchfix-patch"
print("ISDIR", os.path.isdir(base), os.listdir(base) if os.path.isdir(base) else None)
if os.path.isdir(base):
    for f in sorted(os.listdir(base)):
        p = os.path.join(base, f)
        if os.path.isfile(p):
            data = open(p, errors="replace").read()
            print(f"=== {f} len={len(data)}")
            # print lines mentioning errors/asserts first
            for ln in data.splitlines():
                if any(w in ln for w in ("Error", "assert", "Traceback", "anchor", "BACKUP", "PHASE_HASHES", "SRC_LEN")):
                    print("HIT:", ln[:300])
            print("--- tail ---")
            print(data[-1500:])
print("PROGRESS BACKUPS:", glob.glob("~/joe-link/*.bak-*opt-progress*"))
print("SRC has optBarHtml:", "optBarHtml" in open("~/joe-link/joe-link-linux.py").read())
print(subprocess.run(["ls","-la","~/joe-link/joe-link-linux.py"], capture_output=True, text=True).stdout)
print("READ2_HOLD", flush=True)
time.sleep(25)
print("[done] opt-watchfix-read2")
