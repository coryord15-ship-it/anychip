#!/usr/bin/env python3
"""Build jobs 159 (harvest 115/116) and 160 (chest rescue) as pure
clones of the santa-cleared siblings 157 and 150. Data for stems
is parsed from the HARVEST-LIST.md files and the batch
subjects.json pins - never hand-typed."""
import json, re, shutil, sys
from pathlib import Path

WS = Path.home() / "workspace"
HL115 = WS / "goals/my-character-in-a-game-by-christmas/hidden_files/trellis-115-watch/HARVEST-LIST.md"
HL116 = WS / "goals/my-character-in-a-game-by-christmas/hidden_files/trellis-116-watch/HARVEST-LIST.md"

def parse_hl_table(path):
    """Return {stem: (merged_bytes, raw_bytes, [section sizes])}."""
    out = {}
    for line in path.read_text().splitlines():
        if not line.startswith("| ") or "1024cascade" in line or "Subject" in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        stem = cells[0]
        m = re.match(r"([\d,]+) B", cells[1])
        r = re.match(r"([\d,]+) B", cells[2])
        if not m or not r:
            continue
        secs = [int(x.replace(",", "")) for x in
                re.findall(r"sec\d+ ([\d,]+) B", cells[3])]
        out[stem] = (int(m.group(1).replace(",", "")),
                     int(r.group(1).replace(",", "")), secs)
    return out

def pins(batch_pkg, stems):
    doc = json.loads((WS / batch_pkg / "job/subjects.json").read_text())
    got = {}
    for s in doc["subjects"]:
        if s["stem"] in stems:
            got[s["stem"]] = (s["expected_sha256"], s["expected_size_bytes"])
    assert set(got) == set(stems), (batch_pkg, set(stems) - set(got))
    return got

A115 = ["bucket-rope", "bucket-iron", "helmet", "lantern", "longsword",
        "map-scroll", "potion-trio"]
A116 = ["lantern-feywild-orb", "pendant-eternal-blossom", "lantern-golem-core",
        "lantern-abyssal-maw", "lantern-feywild-cage", "sconce-dragons-tear",
        "lamp-arcane-orrery"]

t115 = parse_hl_table(HL115)
t116 = parse_hl_table(HL116)
p115 = pins("trellis-batch-props-b-20261029", A115)
p116 = pins("trellis-batch-props-c-20261029", A116)

subjects = []
for stems, table, pn in ((A115, t115, p115), (A116, t116, p116)):
    for stem in stems:
        merged, raw, secs = table[stem]
        sha, size = pn[stem]
        subjects.append({
            "family": "prop", "input_sha256": sha, "input_size_bytes": size,
            "lane_subdir": "props", "merged_size_bytes": merged,
            "raw_size_bytes": raw,
            "sections": [{"index": i, "size_bytes": s}
                         for i, s in enumerate(secs)],
            "stem": stem})
assert len(subjects) == 14
# chest facts for the docs (parsed, not typed)
chest = {}
for line in HL115.read_text().splitlines():
    m = re.match(r"\| (chest-[ab]) \| ([\d,]+) B \| (\d+)/\d+ exported", line)
    if m:
        chest[m.group(1)] = (int(m.group(2).replace(",", "")), int(m.group(3)))
assert chest == {"chest-a": (273326024, 32), "chest-b": (276252572, 33)}, chest
print("parsed OK: 14 harvest subjects; chest:", chest)

# ---------------- docstring surgery ----------------

def replace_docstring(text, new_doc):
    i = text.index('"""')
    j = text.index('"""', i + 3)
    return text[:i] + new_doc + text[j + 3:]

def body_after_docstring(text):
    j = text.index('"""', text.index('"""') + 3)
    return text[j + 3:]

HARVEST_DOC = '''"""harvest.py - TRELLIS batch-115/116 harvest (job
joe-20261030-159).

THE single verdict owner for this package (single-file job
package law): inventory, size-identity gating, hash pinning,
the structural + extent gates, delivery, results.json and
the exit verdict all live in this one file.
harvest_run.sh only does stage-0 tree asserts, invokes this
file, and delivers its outputs; TRELLIS-AMD-RUN.ps1 only
mirrors the package, runs the WSL stage, and files
results.json as report.json.

What this job is
----------------
VERIFY-AND-DELIVER ONLY. No generation, no merge. Batch
115 (Props B, joe-20261029-115) ran 2026-10-30 01:17:04-
06:35:39 EDT and batch 116 (Props C - Lanterns,
joe-20261029-116) ran 06:35:45-09:06:52 EDT, both on the
OLD batch chassis, and were paper-verdicted 0/11 and 0/7
by that chassis's whole-log OutOfMemoryError grep (the
match is the Phase G fp32-GEMM reproducer, which OOMs on
every run including passing ones). The Phase-J-scoped
re-grades of 2026-10-30 (all 18 gen logs read in full)
proved 14 subjects generation-complete with merged GLBs:
7 from batch 115 (bucket-rope, bucket-iron, helmet,
lantern, longsword, map-scroll, potion-trio) and all 7
from batch 116 (lantern-feywild-orb,
pendant-eternal-blossom, lantern-golem-core,
lantern-abyssal-maw, lantern-feywild-cage,
sconce-dragons-tear, lamp-arcane-orrery). Each log records
"Phase J done" and an in-tree checker block ending
"[glb] OK" for its merged GLB. The old chassis convicted
every subject before harvest, so the merged GLBs were
never delivered and sit in the tree output dir
(C:\\\\trellis-amd-port-20261023\\\\output\\\\). The plans of
record are the two HARVEST-LIST.md files (goal
hidden_files, trellis-115-watch and trellis-116-watch);
job/stems.json carries their tables plus the
batch-115/116 input pins.

NOT this job: batch 115's chest-a and chest-b also
completed generation but were killed at the in-process
merge - they have no merged GLB and ride job 160's merge
rescue. Batch 115's supply-crate and strongbox are
genuine Phase J decode OOMs (no sections, no GLB) and are
not harvestable by any verify-and-deliver job.

Per subject, in order:

  1. SIZE IDENTITY. The merged GLB (<stem>-1024cascade
     .glb), the raw pre-simplify GLB (<stem>-1024cascade
     -raw-presimplify.glb), and every planned section
     (<stem>-1024cascade-sec<N>.glb) must exist in the tree
     output dir with sizes EXACTLY matching stems.json,
     and no unplanned section file may be present. The
     output dir is shared across batches: a mismatch means
     the file on disk is not the artifact jobs 115/116
     produced (later overwrite or wrong file) - the
     subject stops INCOMPLETE with the mismatch recorded.
     Nothing is substituted, ever.
  2. HASHES. sha256 of the raw pre-simplify GLB (the
     canonical output identity, registry law - currently
     NOT RECORDED for all 14) and of the merged GLB (the
     deliverable hash).
  3. CHECKER. The tree's pinned check_glb.py (r40 pin,
     asserted at stage 0) re-run on the merged GLB AS IT
     SITS ON DISK NOW. The harvest verdict rests on the
     harvested bytes, not the gen log's memory of them.
  4. EXTENT GATE. The merged GLB's true streamed POSITION
     bounds vs the raw pre-simplify GLB's, under ALL 48
     signed axis permutations, with generate.py's
     bounds_mismatch rule and tolerances UNCHANGED (the
     job-147/150 frame correction: the tree's axis 1<->2
     swap family is a frame property, recorded, never
     "fixed" by rewriting bytes). PASS when any frame
     satisfies the rule; results record the winning frame
     (closest endpoints; identity preferred on ties) and,
     on failure, the best frame's failures. Job 150 proved
     some shortfalls are genuine under every frame
     (crate-rune/cube/low): a bounds FAIL is a real
     INCOMPLETE - never forced.
  5. DELIVERY (the merged chassis's ship semantics; legs
     independent, each sha-verified by an atomic temp +
     rename copy):
       leg "harvest":       merged GLB -> the job output
                            dir as <stem>.glb; on success
                            the <stem>.baked.json sidecar
                            is written beside it (chassis
                            format: stem + input sha256
                            from the batch-115/116 pin +
                            GLB sha256; temp + rename; a
                            sidecar failure is a warning,
                            never an outcome change).
       leg "raw-harvest":   raw GLB -> the job output dir
                            as <stem>-raw.glb.
       leg "lane-delivery": merged GLB -> the Drive lane
                            file <lane root>/<lane_subdir>/
                            <stem>.glb (props for all 14
                            subjects), sourced from the
                            job-output copy when that leg
                            landed, else from the tree.
     A failed leg is recorded in delivery_failures and the
     subject is BAKED-UNDELIVERED with artifact_safe_at
     naming where the verified GLB sits (job output, else
     lane, else the tree source) - a delivery failure is
     NEVER a subject failure (Cory's harvest-phase ruling).

Verdict law: every outcome derives from STRUCTURED evidence
gathered by this file - file inventory, sizes, hashes,
subprocess exit codes, streamed bounds read-back. NOTHING
in this file greps any log for an error string; the
whole-log grep is the bug being harvested around.

Per-subject outcomes (terminal set):
  HARVESTED        size identity + both gates passed and
                   every delivery leg verified.
  BAKED-UNDELIVERED
                   size identity + both gates passed; at
                   least one delivery leg failed (recorded
                   per leg, with artifact_safe_at).
  INCOMPLETE       evidence failed: a size/missing/extra
                   mismatch, a -bounds-fail artifact from
                   the build, check_glb failure on the
                   on-disk bytes, a bounds failure under
                   EVERY signed frame, or unreadable GLB
                   structure. The artifact stays on the PC;
                   nothing is delivered; nothing is deleted.
  INVENTORIED      no artifacts exist for the stem at all.
Job verdict: DONE when stage 0 passed and every subject
reached a terminal outcome (per-subject INCOMPLETE rows are
data, never a job failure - the batch chassis law); FAIL
only on infrastructure failure (tree output dir missing,
stems table unreadable, results.json unwritable, or a
subject table that does not cover the stems file). Interim
results.json writes (after every subject) always read
IN-PROGRESS; only the final write may read DONE.

READ-ONLY against the tree: this file reads the tree output
dir and runs the tree's pinned checker; it writes only into
the job output dir, the lane, its run dir, and sidecars in
the job output dir. It deletes nothing in the tree, the
lanes, or the job output (the launcher's robocopy /MIR
refreshes only the job's own disposable staging mirror;
the move-don't-copy removal of tree originals is a
separate, later, exact-path order - not this job).

Environment / arguments (harvest_run.sh sets them; tests
override to point at fixture trees):
  --trellis-pkg   the PC TRELLIS package (default env
                  TRELLIS_PKG_WSL or
                  /mnt/c/trellis-amd-port-20261023)
  --lane-root     the Drive lane root (default env
                  HARVEST_LANE_WSL or
                  ~/My Drive/
                  ShadowPixel-AB-Lane - the chassis's own
                  BATCH_LANE_WSL default)
  --job-out       the job output dir (default env
                  HARVEST_HOME + /out)
  --run-dir       this run's dir (results.json + scratch)
  --stems         job/stems.json
"""'''

RESCUE_DOC = '''"""rescue.py - TRELLIS props merge rescue (job joe-20261030-160).

THE single verdict owner for this package (single-file job
package law): inventory, section-set certification, the
fresh-process merge, the gates, staging, results.json and
the exit verdict all live in this one file. rescue_run.sh
only does stage-0 tree asserts, invokes this file, and
delivers its outputs; TRELLIS-AMD-RUN.ps1 only mirrors the
package, runs the WSL stage, and files results.json as
report.json.

What this job is
----------------
The batch-115 sibling of job 150 (props merge rescue, same
design, same verdict owner shape). Batch 115 (Props B,
joe-20261029-115) filed all 11 subjects FAILED with
"torch.OutOfMemoryError in the generation log". That
verdict was the chassis's whole-log grep matching the
Phase G fp32-GEMM reproducer, which OOMs on every run
including passing ones. The Phase-J-scoped re-grade
(2026-10-30, HARVEST-LIST.md in trellis-115-watch)
established the per-subject truth. TWO subjects completed
generation and exported complete section sets, then
generate.py was SIGKILLed (Linux OOM killer, system RAM -
the process still held gigabytes of decode state under
the 24 GB WSL cap) at the final in-process merge
(build-inside.sh line 2370): chest-a (32 sections,
9,658,269 voxels decoded) and chest-b (33 sections,
9,760,381 voxels decoded) - both in the hero-house size
class, which is why the in-process merge blew the cap.
Their section GLBs and raw pre-simplify GLBs (chest-a
273,326,024 B; chest-b 276,252,572 B) survive in the tree
output dir (/mnt/c/trellis-amd-port-20261023/output/,
named <stem>-1024cascade-sec<N>.glb, all in ONE shared
coordinate space - generate.py's sectioned export subsets
one mesh; coords stay absolute). This job finishes the
dead merge step for exactly those two stems, in a fresh
memory-light process, the job-150 way:

  1. INVENTORY the tree output dir per stem: merged
     <stem>-1024cascade.glb presence/size, the section
     files (count + per-file + total size), the raw
     pre-simplify GLB (<stem>-1024cascade-raw-
     presimplify.glb - hashed: its sha256 is the
     canonical output identity), the post-simplify
     sibling, and any -bounds-fail artifact.
  2. CERTIFY the section set from the subject's OWN
     generation log (the batch run dir's gen-<stem>.log):
     a set is COMPLETE only when every planned section
     index carries a bounds-gate PASS verdict line, no
     index carries a skip, and every PASS section file
     is on disk non-empty. Anything less is INCOMPLETE -
     never merged into a fake whole.
  3. MERGE a complete set in a per-stem worker
     subprocess (this same file, --merge-one): pure-
     stdlib GLB chunk surgery, section BIN chunks
     streamed from disk in 1 MiB blocks, buffer content
     BYTE-EXACT; one mesh per section under one scene -
     the same shape generate.py's own merge produced.
     Peak RSS is measured and recorded per stem.
  4. GATE the merged GLB exactly as the build does,
     with ONE diagnosed correction (below): (a) the
     tree's own pinned check_glb.py, and (b) the build's
     post-merge bounds rule (generate.py's
     bounds_mismatch tolerances, unchanged) against the
     raw pre-simplify GLB's bounds.
  5. STAGE the verified GLB into batch 115's staging-out
     dir (<batch home>/out/<stem>.glb, atomic temp +
     rename, sha256-verified), with the raw beside it as
     <stem>-raw.glb on a best-effort verified copy.
     NOTHING on the PC is deleted; the tree output dir
     is only ever read; stage 0 (rescue_run.sh) asserts
     the r40 stamp + check_glb pin and that is the whole
     tree interaction.

THE BOUNDS-FRAME CORRECTION (inherited from job 150):
job 147's bounds gate compared the merged GLB's bounds
against the raw GLB's bounds in the IDENTITY frame and
convicted five building stems. The post-147 diagnosis
(BOUNDS-DIAGNOSIS.md in the 147 work dir) proved from
147's own results.json numbers that the section files'
axis frame differs from the raw GLB's by an axes 1<->2
swap in every merged stem examined, in two cases with a
sign flip on one swapped axis (house-b: merged axis 2 =
-(raw axis 1)); three of the five "failures" were
complete geometry sitting in a rotated frame (two clean
permutations, one near-permutation), one was a
permutation PLUS a genuine shortfall, one was genuinely
short in every frame. The section merge in this file
does NOT re-axis any vertex data (buffers are byte-exact
- the same property 150's merge had), so a rescued chest
GLB may likewise sit in a permuted frame relative to its
raw. The bounds gate therefore compares under ALL 48
signed axis permutations (6 permutations x 8 sign
combinations): a stem PASSES when ANY signed permutation
satisfies the build's bounds rule, and results.json
reports WHICH frame matched (perm + signs, "identity"
when the plain frame matched; among passing frames the
reported one is the closest in endpoint deviation, so a
small axis asymmetry inside tolerance cannot misreport
the true frame). When no permutation passes, the failure
is reported under the best-scoring frame (least total
exceedance of the rule), so a genuine shortfall still
reads as a genuine shortfall - keep and wall-section
(147) fail under every frame by 0.17 / 0.14, far outside
tolerance; the permutation test cannot launder missing
volume. A stem that matches only under a permutation is
MERGED with the frame noted - its geometry is complete;
the frame difference is a property of the section export,
and it is recorded, never silently "fixed" by rewriting
vertex bytes in a rescue whose law is byte-exactness.

Verdict law (the rescue's reason to exist): every outcome
below derives from STRUCTURED evidence gathered by this
file - file inventory, the subject's own per-section
verdict lines, subprocess exit codes, hashes. NOTHING in
this file greps any log for an error string to convict a
subject; the whole-log OutOfMemoryError grep is the bug
being rescued from and it is not repeated here.

Per-stem outcomes (terminal set):
  MERGED           complete section set merged fresh by
                   this job, gates passed (bounds under
                   the identity frame or a reported
                   signed permutation), staged.
  ALREADY-COMPLETE the build's merged GLB already existed
                   in the tree output dir; verified and
                   staged by this job.
  INCOMPLETE       partial or unverifiable evidence:
                   skipped/missing sections, missing gen
                   log with partial artifacts, a bounds-
                   fail artifact from the build, a bounds
                   failure under EVERY signed permutation,
                   or a merge/gate/staging failure.
                   Reported with its counts and reason,
                   never faked.
  INVENTORIED      no generation evidence exists for the
                   stem at all (never attempted).
Job verdict: DONE when stage 0 passed and every stem
reached a terminal outcome (per-stem INCOMPLETE rows are
data, never a job failure - the batch chassis law);
FAILED only on infrastructure failure (tree output dir
missing, zero stems processed, results.json unwritable).
Interim results.json writes (after every stem) always
read IN-PROGRESS; only the final write may read DONE.

Environment (set by rescue_run.sh; defaults are the PC
paths; tests override them to point at fixture trees):
  RESCUE_HOME         this job's local staging root (WSL)
  DROP_DIR            the staged package root (WSL)
  RESCUE_PKGDIR_WSL   the synced package folder (delivery)
  TRELLIS_PKG_WSL     the PC TRELLIS package (default
                      /mnt/c/trellis-amd-port-20261023)
  RESCUE_BATCH_HOME_PROPS_B  batch home override
"""'''

# ---------------- package A ----------------

SRC_A = WS / "trellis-harvest-118-20261030"
DST_A = WS / "trellis-harvest-115-116-20261030"
if DST_A.exists():
    shutil.rmtree(DST_A)
shutil.copytree(SRC_A, DST_A, ignore=shutil.ignore_patterns("__pycache__"))

# harvest.py: docstring + PKG only
hp = DST_A / "job/harvest.py"
src_hp = (SRC_A / "job/harvest.py").read_text()
new_hp = replace_docstring(hp.read_text(), HARVEST_DOC)
new_hp = new_hp.replace('PKG = "trellis-harvest-118-20261030"',
                        'PKG = "trellis-harvest-115-116-20261030"')
hp.write_text(new_hp)
old_body = body_after_docstring(src_hp).replace(
    'PKG = "trellis-harvest-118-20261030"', 'PKG = "@PKG@"')
new_body = body_after_docstring(new_hp).replace(
    'PKG = "trellis-harvest-115-116-20261030"', 'PKG = "@PKG@"')
assert old_body == new_body, "harvest.py body differs beyond docstring/PKG!"
print("A: harvest.py body byte-identical to 157 beyond docstring + PKG")

# stems.json (compact, sorted keys - the 157 style)
stems_doc = {"package": "trellis-harvest-115-116-20261030",
             "source_batch": "props-b+props-c",
             "source_job": "joe-20261029-115+joe-20261029-116",
             "subjects": subjects}
(DST_A / "job/stems.json").write_text(
    json.dumps(stems_doc, sort_keys=True, separators=(",", ":")) + "\n")

print("A: stems.json written (14 subjects)")

# ---------------- package B ----------------

SRC_B = WS / "trellis-props-rescue-20261030/trellis-props-rescue-20261030"
DST_B_OUT = WS / "trellis-chest-rescue-20261030"
DST_B = DST_B_OUT / "trellis-chest-rescue-20261030"
if DST_B_OUT.exists():
    shutil.rmtree(DST_B_OUT)
shutil.copytree(SRC_B, DST_B, ignore=shutil.ignore_patterns("__pycache__"))

rp = DST_B / "job/rescue.py"
src_rp = (SRC_B / "job/rescue.py").read_text()
new_rp = replace_docstring(rp.read_text(), RESCUE_DOC)
new_rp = new_rp.replace('PKG = "trellis-props-rescue-20261030"',
                        'PKG = "trellis-chest-rescue-20261030"')
rp.write_text(new_rp)
old_body = body_after_docstring(src_rp).replace(
    'PKG = "trellis-props-rescue-20261030"', 'PKG = "@PKG@"')
new_body = body_after_docstring(new_rp).replace(
    'PKG = "trellis-chest-rescue-20261030"', 'PKG = "@PKG@"')
assert old_body == new_body, "rescue.py body differs beyond docstring/PKG!"
print("B: rescue.py body byte-identical to 150 beyond docstring + PKG")

stems_b = {"batches": [{"batch": "props-b",
                        "home_wsl": "/mnt/c/trellis-batch-props-b-20261029",
                        "job_id": "joe-20261029-115",
                        "stems": ["chest-a", "chest-b"]}],
           "package": "trellis-chest-rescue-20261030",
           "tree_output_subdir": "output"}
(DST_B / "job/stems.json").write_text(json.dumps(stems_b, indent=2) + "\n")
print("B: stems.json written (chest-a, chest-b)")
print("BUILD STAGE 1 DONE")
