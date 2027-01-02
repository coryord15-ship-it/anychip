import subprocess, os, sys, time

d = os.path.expanduser("~/anychip-live")
SHA = "fc2f2852ee8440a47d2ed07b0b74dc61041ca938"

def run(cmd, timeout=300, check=True):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
    for line in (r.stdout + r.stderr).strip().splitlines()[-6:]:
        print("  ", line, flush=True)
    print("   exit", r.returncode, flush=True)
    if check and r.returncode != 0:
        print("FAILED — stopping", flush=True); sys.exit(1)
    return r

run(["git", "fetch", "origin"], timeout=600)
run(["git", "checkout", SHA])
r = run(["git", "rev-parse", "HEAD"], check=False)
head = r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
print("HEAD now:", head, flush=True)
if head != SHA:
    print("HEAD MISMATCH — stopping", flush=True); sys.exit(1)

print("=== launching firsttimer ===", time.strftime("%H:%M:%S"), flush=True)
t0 = time.time()
p = subprocess.Popen([sys.executable, "-m", "anychip.firsttimer", "--sha", SHA],
                     cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print(f"=== firsttimer exit {p.returncode} after {time.time()-t0:.0f}s ===", flush=True)

print("--- results/first-timer/ ---", flush=True)
base = os.path.join(d, "results", "first-timer")
if os.path.isdir(base):
    for name in sorted(os.listdir(base)):
        sub = os.path.join(base, name)
        if os.path.isdir(sub):
            for f in sorted(os.listdir(sub)):
                fp = os.path.join(sub, f)
                print("  ", name + "/" + f, os.path.getsize(fp), flush=True)
print("done", flush=True)
