import subprocess, os, time, sys, glob

d = os.path.expanduser("~/anychip-live")
def run(cmd, timeout=300, check=True):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
    tail = (r.stdout + r.stderr).strip().splitlines()
    for line in tail[-8:]:
        print("  ", line, flush=True)
    print("   exit", r.returncode, flush=True)
    if check and r.returncode != 0:
        print("FAILED — stopping", flush=True); sys.exit(1)
    return r

# 1. wait for the log file to sync down from Dropbox
cands = [os.path.expanduser(p) for p in [
    "~/Dropbox/joe-link/jobs/20270101-ac-submit/FRESH-RUN-RERUN-LOG.md",
    "~/Dropbox/Dropbox/joe-link/jobs/20270101-ac-submit/FRESH-RUN-RERUN-LOG.md",
]]
found = None
for i in range(36):
    for c in cands:
        if os.path.isfile(c) and os.path.getsize(c) == 16315:
            found = c; break
    if found: break
    if i == 0:
        for g in glob.glob(os.path.expanduser("~/Dropbox/**/FRESH-RUN-RERUN-LOG.md"), recursive=True):
            print("  glob found:", g, os.path.getsize(g), flush=True)
    time.sleep(5)
print("log file:", found, flush=True)
if not found:
    print("LOG NOT SYNCED — stopping", flush=True); sys.exit(1)

# 2. git identity (repo-local, GitHub noreply)
run(["git", "config", "user.name", "coryord15-ship-it"])
run(["git", "config", "user.email", "coryord15-ship-it@users.noreply.github.com"])

# 3. branch
run(["git", "checkout", "-b", "data/gfx1201/fresh-run-rerun"])

# 4. assemble results
dest = os.path.join(d, "results", "first-timer", "2027-01-01-rig")
os.makedirs(dest, exist_ok=True)
run(["cp", found, os.path.join(dest, "FRESH-RUN-RERUN-LOG.md")])
run(["mv", os.path.join(d, "live-run-output.txt"),
     os.path.join(dest, "live-run-output.txt")])

# 5. stage + commit
run(["git", "add", "chips/amd/gfx1201/records/unit_c977798489661b4c",
     "results/first-timer"])
r = run(["git", "status", "--porcelain"], check=False)
msg = ("Fresh-run rerun results — rig pass at 280627f\n\n"
       "Steps 3-15 executed on the owner's rig (RX 9070 XT / gfx1201) "
       "from the verified clone at 280627fcd78760214574cec2175456fb2f764347.\n"
       "- New unit record from chip init (unit_c977798489661b4c)\n"
       "- Live run output (step 13): 9,072 cells, exit 0, verification "
       "UNVERIFIED as the tool labels it\n"
       "- FRESH-RUN-RERUN-LOG.md: full first-timer record — D1-D4 retests, "
       "rig deps gaps, and the pytest doc-order defect (chip init at step 8 "
       "adds a second unit; 6 test_compare tests then fail on n1 assertions: "
       "6 failed / 357 passed / 3 skipped on the rig)\n\n"
       "AI-assisted (Muse)")
run(["git", "commit", "-m", msg])

# 6. push via SSH (origin was the HTTPS clone URL; the rig's key is SSH)
run(["git", "remote", "set-url", "origin",
     "git@github.com:coryord15-ship-it/anychip.git"])
run(["git", "push", "-u", "origin", "data/gfx1201/fresh-run-rerun"], timeout=600)
r = run(["git", "rev-parse", "HEAD"], check=False)
print("done", flush=True)
