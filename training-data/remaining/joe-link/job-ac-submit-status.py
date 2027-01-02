import subprocess, os

d = os.path.expanduser("~/anychip-live")
def run(cmd):
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr

print(run(["git", "status", "--porcelain"]), flush=True)
print("--- untracked/modified sizes ---", flush=True)
r = subprocess.run(["git", "status", "--porcelain"], cwd=d,
                   capture_output=True, text=True, timeout=120)
for line in r.stdout.splitlines():
    path = line[3:].strip()
    fp = os.path.join(d, path)
    if os.path.isfile(fp):
        print(f"  {line[:2]} {path} {os.path.getsize(fp)}B", flush=True)
    elif os.path.isdir(fp):
        total = 0; n = 0
        for root, dirs, files in os.walk(fp):
            for f in files:
                total += os.path.getsize(os.path.join(root, f)); n += 1
        print(f"  {line[:2]} {path}/ ({n} files, {total}B)", flush=True)
print("--- results dirs ---", flush=True)
for cand in ["results", "reports"]:
    cd = os.path.join(d, cand)
    if os.path.isdir(cd):
        for root, dirs, files in os.walk(cd):
            for f in files:
                fp = os.path.join(root, f)
                print("  ", os.path.relpath(fp, d), os.path.getsize(fp), flush=True)
print("done", flush=True)
