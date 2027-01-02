import os, subprocess, sys

HOME = os.path.expanduser("~")
DEST = os.path.join(HOME, "anychip-live")
PIN = "280627fcd78760214574cec2175456fb2f764347"

def run(cmd, cwd=None):
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print("[exit %d]" % p.returncode, flush=True)
    return p.returncode

print("user:", os.environ.get("USER"), "HOME:", HOME, flush=True)
run(["git", "--version"])
run(["python3", "--version"])
if os.path.exists(DEST):
    print("STOP: %s already exists; not touching it." % DEST, flush=True)
    sys.exit(3)
print("--- clone attempt 1: documented HTTPS form ---", flush=True)
rc = run(["git", "clone", "https://github.com/coryord15-ship-it/anychip.git", DEST])
form = "https"
if rc != 0:
    print("HTTPS clone FAILED (rc=%d); falling back to SSH form." % rc, flush=True)
    if os.path.exists(DEST):
        print("STOP: partial %s exists after failed HTTPS clone; not deleting." % DEST, flush=True)
        sys.exit(4)
    print("--- clone attempt 2: SSH form ---", flush=True)
    rc = run(["git", "clone", "git@github.com:coryord15-ship-it/anychip.git", DEST])
    form = "ssh"
    if rc != 0:
        print("STOP: SSH clone also failed (rc=%d)." % rc, flush=True)
        sys.exit(5)
print("CLONE_FORM_USED:", form, flush=True)
rc = run(["git", "-C", DEST, "checkout", "--detach", PIN])
if rc != 0:
    print("STOP: checkout failed.", flush=True)
    sys.exit(6)
p = subprocess.run(["git", "-C", DEST, "rev-parse", "HEAD"],
                   capture_output=True, text=True)
head = p.stdout.strip()
print("HEAD:", head, flush=True)
print("PIN :", PIN, flush=True)
print("HEAD_MATCH:", head == PIN, flush=True)
run(["git", "-C", DEST, "status", "--porcelain"])
print("AC3-CLONE DONE", flush=True)
