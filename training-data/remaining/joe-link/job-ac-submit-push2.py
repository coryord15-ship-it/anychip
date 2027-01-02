import subprocess, os, sys

d = os.path.expanduser("~/anychip-live")
def run(cmd, timeout=300, check=True):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
    for line in (r.stdout + r.stderr).strip().splitlines()[-8:]:
        print("  ", line, flush=True)
    print("   exit", r.returncode, flush=True)
    if check and r.returncode != 0:
        print("FAILED — stopping", flush=True); sys.exit(1)
    return r

summary = """# Fresh-run rerun — rig results summary

Tree: coryord15-ship-it/anychip @ 280627fcd78760214574cec2175456fb2f764347
(HEAD verified exact, clean tree, fresh HTTPS clone as documented.)
Rig: RX 9070 XT (gfx1201) + RX 5700 XT (gfx1010) + gfx1036 iGPU,
Ryzen 9 9900X3D, ROCm 7.2.4. Steps 3-15 of AGENTS.md executed
2027-01-01 by Muse (Joe) under the owner's approvals.

- Install: venv + pip install -e .[dev] exit 0; --version 0.1.0.
- deps check (rig): 14 entries — present 8, needs-evidence 2,
  wrong-version 1, missing 3. Gaps: pytorch-rocm (missing; the check
  does not see the rig's gpu-venv torch), vulkan-radv (found Vulkan
  1.3.275 vs pin RADV 25.2.8 / Vulkan 1.4.318), aiter (missing,
  UNPINNED), asan-diagnostic (missing, UNPINNED).
  pinned_lane_ok: false. Dry-run installed nothing (owner's fence).
- inventory: 11 devices; ROCm rows name gfx1201/gfx1010/gfx1036.
- chip init --device gfx1201: exit 0; added unit
  unit_c977798489661b4c (included in this PR).
- questions stats: DERIVED tags source, 2000 questions, no FIXTURE.
- pytest on the rig: 6 failed / 357 passed / 3 skipped. All 6 in
  tests/test_compare.py, caused by chip init's second unit
  (n1-honesty assertions). DOC-ORDER DEFECT: documented order
  (chip init step 8 before pytest step 10) breaks the suite on a
  rig whose chip already has records.
- plan: exit 0. Fake run --stop-after 8: exit 0.
- LIVE run (step 13): exit 0 in ~60 s, 9,072 cells, dry_run false,
  verification UNVERIFIED (tool's own label); live power/thermal
  reads captured. Full output: live-run-output.txt in this folder.
  Per the repo's own disclosure, this is the stage-0 validity
  snapshot plus wall records — the per-family live harnesses live
  outside this tree.
- report gfx1201: exit 0; card carries the settled values and
  self-marks 29 verdicts STALE.

The full narrative log (FRESH-RUN-RERUN-LOG.md) follows in a
separate commit once its transfer to the rig lands; this summary
carries the same verdicts.
"""

dest = os.path.join(d, "results", "first-timer", "2027-01-01-rig")
os.makedirs(dest, exist_ok=True)
with open(os.path.join(dest, "SUMMARY.md"), "w") as f:
    f.write(summary)
src = os.path.join(d, "live-run-output.txt")
if os.path.isfile(src):
    run(["mv", src, os.path.join(dest, "live-run-output.txt")])
else:
    print("live-run-output.txt already moved or missing:", os.listdir(dest), flush=True)

run(["git", "config", "user.name", "coryord15-ship-it"])
run(["git", "config", "user.email", "coryord15-ship-it@users.noreply.github.com"])
r = run(["git", "checkout", "-b", "data/gfx1201/fresh-run-rerun"], check=False)
if r.returncode != 0:
    run(["git", "checkout", "data/gfx1201/fresh-run-rerun"])
run(["git", "add", "chips/amd/gfx1201/records/unit_c977798489661b4c",
     "results/first-timer"])
run(["git", "status", "--porcelain"], check=False)
msg = ("Fresh-run rerun results — rig pass at 280627f\n\n"
       "Steps 3-15 executed on the owner's rig from the verified clone. "
       "Contents: the chip-init unit record, the step-13 live-run output, "
       "and SUMMARY.md (deps gaps, the pytest doc-order defect: 6 failed / "
       "357 passed on the rig, live run UNVERIFIED per the tool's label).\n\n"
       "AI-assisted (Muse)")
run(["git", "commit", "-m", msg])
run(["git", "remote", "set-url", "origin",
     "git@github.com:coryord15-ship-it/anychip.git"])
run(["git", "push", "-u", "origin", "data/gfx1201/fresh-run-rerun"], timeout=600)
run(["git", "rev-parse", "HEAD"], check=False)
print("done", flush=True)
