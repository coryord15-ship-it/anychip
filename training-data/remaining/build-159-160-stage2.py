#!/usr/bin/env python3
"""Stage 2: launchers, tests, job files for packages A (159) and B (160).
Headers (comment blocks) are rewritten for the new jobs; every
executable line is carried over with only package-name / path /
job-id string substitutions."""
import json
from pathlib import Path

WS = Path.home() / "workspace"
A = WS / "trellis-harvest-115-116-20261030"
B = WS / "trellis-chest-rescue-20261030/trellis-chest-rescue-20261030"

def head_replace(path, marker, new_head, keep_first_line=True):
    text = path.read_text()
    lines = text.split("\n")
    idx = next(i for i, ln in enumerate(lines) if marker in ln)
    first = lines[0] + "\n" if keep_first_line else ""
    rest = "\n".join(lines[idx:])
    path.write_text(first + new_head + rest)

def sub(path, pairs):
    text = path.read_text()
    for old, new in pairs:
        text = text.replace(old, new)
    path.write_text(text)

# ---------------- A: harvest_run.sh ----------------
A_RUN_HEAD = """# =====================================================================
# harvest_run.sh - TRELLIS batch-115/116 harvest
# (job joe-20261030-159), WSL stage. THIN wrapper by design
# (single-file verdict law): stage-0 tree asserts live here;
# every inventory, gate, delivery and verdict decision lives
# in job/harvest.py, the package's single verdict owner. This
# script invokes it and delivers its outputs.
#
# What the job does (full brief in job/harvest.py): batches
# 115 (Props B) and 116 (Props C - Lanterns) were
# paper-verdicted 0/11 and 0/7 by the old chassis's whole-log
# OutOfMemoryError grep; the 2026-10-30 Phase-J-scoped
# re-grades proved 14 subjects generation-complete, their
# merged GLBs written to the tree output dir
# (C:\\trellis-amd-port-20261023\\output\\) and never
# delivered. This job verifies each on-disk GLB (size
# identity against the gen-log records in job/stems.json,
# hash-pins the raw pre-simplify GLB, re-runs the tree's
# pinned check_glb on the harvested bytes, applies the
# frame-corrected extent gate - all 48 signed axis frames,
# the build's tolerances unchanged) and delivers the
# verified GLBs to the job output dir and their Drive lane
# files (props for all 14) under the merged chassis's
# baked-undelivered delivery semantics. It installs NO
# tree input, writes NOTHING into the tree, and deletes
# NOTHING anywhere.
#
# Environment (set by TRELLIS-AMD-RUN.ps1 for this process):
#   HARVEST_HOME       local staging root (WSL form)
#   DROP_DIR           this staged package root (WSL form)
#   HARVEST_PKGDIR_WSL the SYNCED package folder the worker
#                      launched (delivery input)
#   TRELLIS_PKG_WSL    the PC TRELLIS package's WSL path
#                      (default /mnt/c/trellis-amd-port-20261023)
#   HARVEST_LANE_WSL   the Drive lane root's WSL path
#                      (default ~/My Drive/
#                      ShadowPixel-AB-Lane)
# =====================================================================
"""
sub(A / "job/harvest_run.sh", [
    ("trellis-harvest-118-20261030", "trellis-harvest-115-116-20261030"),
    ("trellis-harvest-118-latest", "trellis-harvest-115-116-latest"),
    ("joe-20261030-157", "joe-20261030-159")])
head_replace(A / "job/harvest_run.sh", "set -uo pipefail", A_RUN_HEAD)

# ---------------- A: ps1 ----------------
A_PS1_HEAD = """# TRELLIS-AMD-RUN.ps1 - TRELLIS batch-115/116 harvest job
# (trellis-harvest-115-116-20261030, job joe-20261030-159).
#
# The PC worker's 'trellis-run' handler runs TRELLIS-AMD-RUN.bat
# in THIS package's synced folder ONCE. The job harvests the
# fourteen batch-115/116 subjects whose merged GLBs the old
# chassis never delivered: it verifies each GLB in the tree
# output dir (size identity against the gen-log records,
# hash-pin of the raw pre-simplify GLB, the tree's own pinned
# check_glb re-run on the on-disk bytes, the frame-corrected
# extent gate over all 48 signed axis permutations), then
# delivers the verified GLBs to the job output dir and their
# Drive lane files under baked-undelivered semantics. The
# verdict lives in ONE file, job/harvest.py; this launcher
# mirrors the synced package to a local staging root (the
# proven run-from-local pattern), runs the WSL stage
# (job/harvest_run.sh inside Ubuntu-24.04 as root), and
# copies results.json back to the synced package folder so
# the worker files it into out/<job_id>/report.json. Exit 0
# only if the WSL stage ran AND its verdict was DONE
# (per-subject INCOMPLETE rows ride in the results table,
# not the exit).
#
# Environment-mutation law (this file): NO persistent env
# mutation - no setx, no [Environment]::SetEnvironmentVariable.
# The only assignments are $env: variables scoped to THIS
# powershell.exe process and its children; they die with the
# process. No scheduled tasks, no startup entries, no services.

"""
sub(A / "TRELLIS-AMD-RUN.ps1", [
    ("trellis-harvest-118-20261030", "trellis-harvest-115-116-20261030"),
    ("joe-20261030-157", "joe-20261030-159")])
head_replace(A / "TRELLIS-AMD-RUN.ps1", "$ErrorActionPreference",
             A_PS1_HEAD, keep_first_line=False)

# ---------------- A: bat ----------------
A_BAT_HEAD = """rem TRELLIS-AMD-RUN.bat - TRELLIS batch-115/116 harvest job
rem (trellis-harvest-115-116-20261030). The PC worker's
rem 'trellis-run' handler runs this file once (hard-coded
rem launcher name - see DROP-NOTES.md). It hands off to the
rem PowerShell stage, which mirrors the package to a local
rem staging root and runs the harvest job (stage-0 tree
rem assert, size identity against the gen-log records,
rem hash pins, the tree's pinned check_glb gate + the
rem frame-corrected extent gate, verified delivery to the
rem job output dir and the Drive lanes) inside WSL. The
rem batch file returns the PowerShell stage's exit code
rem unchanged. There is NO pause in this launcher, on any
rem path: job 080's launcher pause is what wedged that
rem job's console and got a PASS run stamped INTERRUPTED,
rem and launchers never pause again.

"""
sub(A / "TRELLIS-AMD-RUN.bat", [
    ("trellis-harvest-118-20261030", "trellis-harvest-115-116-20261030")])
head_replace(A / "TRELLIS-AMD-RUN.bat", "setlocal", A_BAT_HEAD)

# ---------------- A: tests ----------------
sub(A / "tests/test_harvest.py", [
    ("trellis-harvest-118-20261030", "trellis-harvest-115-116-20261030")])
ct = A / "tests/worker_contract_test.py"
sub(ct, [
    ("trellis-harvest-118-20261030", "trellis-harvest-115-116-20261030"),
    ("joe-20261030-157", "joe-20261030-159"),
    ("JOB-157.json", "JOB-159.json"),
    ("""EXPECT_STEMS = {
    "staff-amethyst": "props", "staff-ruby-hammer": "props",
    "staff-skull": "props", "staff-orrery": "props",
    "wand-wood-rune": "props", "wand-amber-tip": "props",
    "wand-shadow": "props", "crystal-fluorite-float": "props",
    "elf-sword": "gear-inputs"}""",
     """EXPECT_STEMS = {
    "bucket-rope": "props", "bucket-iron": "props",
    "helmet": "props", "lantern": "props",
    "longsword": "props", "map-scroll": "props",
    "potion-trio": "props", "lantern-feywild-orb": "props",
    "pendant-eternal-blossom": "props",
    "lantern-golem-core": "props",
    "lantern-abyssal-maw": "props",
    "lantern-feywild-cage": "props",
    "sconce-dragons-tear": "props",
    "lamp-arcane-orrery": "props"}"""),
    ("job/stems.json holds the exact 9 batch-118 subjects with\n"
     "   the harvest list's delivery lanes (props x8,\n"
     "   gear-inputs for elf-sword).",
     "job/stems.json holds the exact 14 batch-115/116 subjects\n"
     "   with the harvest lists' delivery lanes (props x14).")])

# ---------------- B: rescue_run.sh ----------------
B_RUN_HEAD = """# =====================================================================
# rescue_run.sh - TRELLIS chest merge rescue (job
# joe-20261030-160), WSL stage. THIN wrapper by design
# (single-file verdict law): stage-0 tree asserts live here;
# every inventory, merge, gate, staging and verdict decision
# lives in job/rescue.py, the package's single verdict owner.
# This script invokes it and delivers its outputs.
#
# What the job does (full brief in job/rescue.py): batch
# 115 (Props B) filed all 11 subjects FAILED on a whole-log
# OutOfMemoryError grep that matched the Phase G reproducer;
# the 2026-10-30 Phase-J-scoped re-grade proved two subjects
# (chest-a, chest-b) had in fact generated completely -
# every section exported, every section bounds gate PASS -
# and the Linux OOM killer killed generate.py at the
# in-process merge step, leaving complete certified section
# GLB sets in the tree output dir. This job merges those
# sections in a fresh memory-light process, gates the
# results with the tree's own check_glb + the build's
# post-merge bounds rule (frame-corrected: all 48 signed
# axis permutations, per job 147's BOUNDS-DIAGNOSIS), and
# stages the rescued GLBs into batch 115's own staging-out
# dir. It installs NO tree input, writes NOTHING into the
# tree, and deletes NOTHING anywhere.
#
# Environment (set by TRELLIS-AMD-RUN.ps1 for this process):
#   RESCUE_HOME       local staging root (WSL form)
#   DROP_DIR          this staged package root (WSL form)
#   RESCUE_PKGDIR_WSL the SYNCED package folder the worker
#                     launched (delivery input)
#   TRELLIS_PKG_WSL   the PC TRELLIS package's WSL path
#                     (default /mnt/c/trellis-amd-port-20261023)
# =====================================================================
"""
sub(B / "job/rescue_run.sh", [
    ("trellis-props-rescue-20261030", "trellis-chest-rescue-20261030"),
    ("trellis-props-rescue-latest", "trellis-chest-rescue-latest"),
    ("joe-20261030-150", "joe-20261030-160")])
head_replace(B / "job/rescue_run.sh", "set -uo pipefail", B_RUN_HEAD)

# ---------------- B: ps1 ----------------
B_PS1_HEAD = """# TRELLIS-AMD-RUN.ps1 - TRELLIS chest merge rescue job
# (trellis-chest-rescue-20261030, job joe-20261030-160).
#
# The PC worker's 'trellis-run' handler runs TRELLIS-AMD-RUN.bat
# in THIS package's synced folder ONCE. The job finishes the
# merge step that the Linux OOM killer interrupted for
# batch 115 (Props B): it inventories the tree output
# dir for the 2 merge-killed chest stems, merges each complete
# certified section set in a fresh memory-light process,
# gates the results with the tree's own pinned check_glb and
# the build's post-merge bounds rule (frame-corrected over
# all 48 signed axis permutations, per job 147's bounds
# diagnosis), and stages the rescued
# GLBs into batch 115's own staging-out dir. The verdict
# lives in ONE file, job/rescue.py; this launcher mirrors the
# synced package to a local staging root (the proven
# run-from-local pattern), runs the WSL stage
# (job/rescue_run.sh inside Ubuntu-24.04 as root), and copies
# results.json back to the synced package folder so the
# worker files it into out/<job_id>/report.json. Exit 0 only
# if the WSL stage ran AND its verdict was DONE (per-stem
# INCOMPLETE rows ride in the results table, not the exit).
#
# Environment-mutation law (this file): NO persistent env
# mutation - no setx, no [Environment]::SetEnvironmentVariable.
# The only assignments are $env: variables scoped to THIS
# powershell.exe process and its children; they die with the
# process. No scheduled tasks, no startup entries, no services.

"""
sub(B / "TRELLIS-AMD-RUN.ps1", [
    ("trellis-props-rescue-20261030", "trellis-chest-rescue-20261030"),
    ("joe-20261030-150", "joe-20261030-160")])
head_replace(B / "TRELLIS-AMD-RUN.ps1", "$ErrorActionPreference",
             B_PS1_HEAD, keep_first_line=False)

# ---------------- B: bat ----------------
B_BAT_HEAD = """rem TRELLIS-AMD-RUN.bat - TRELLIS chest merge rescue job
rem (trellis-chest-rescue-20261030). The PC worker's
rem 'trellis-run' handler runs this file once (hard-coded
rem launcher name - see DROP-NOTES.md). It hands off to the
rem PowerShell stage, which mirrors the package to a local
rem staging root and runs the rescue job (stage-0 tree
rem assert, inventory of the tree output dir, fresh-process
rem merge of the surviving section GLBs, the tree's own
rem check_glb gate + the frame-corrected post-merge bounds
rem rule, staging into batch 115's out dir) inside WSL. The batch file
rem returns the PowerShell stage's exit code unchanged.
rem There is NO pause in this launcher, on any path: job
rem 080's launcher pause is what wedged that job's console
rem and got a PASS run stamped INTERRUPTED, and launchers
rem never pause again.

"""
sub(B / "TRELLIS-AMD-RUN.bat", [
    ("trellis-props-rescue-20261030", "trellis-chest-rescue-20261030")])
head_replace(B / "TRELLIS-AMD-RUN.bat", "setlocal", B_BAT_HEAD)

# ---------------- B: tests ----------------
sub(B / "tests/worker_contract_test.py", [
    ("trellis-props-rescue-20261030", "trellis-chest-rescue-20261030"),
    ("JOB-150.json", "JOB-160.json"),
    ("joe-20261030-150", "joe-20261030-160")])
# test_rescue.py stays byte-identical to job 150's (synthetic fixtures).

print("STAGE 2 (launchers + tests) DONE")
