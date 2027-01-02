import os, re, shutil, subprocess, sys

WS = os.path.expanduser("~/workspace")
PACK = os.path.join(WS, "grok-harness-pack")
FILES = os.path.join(PACK, "files")
if os.path.exists(PACK):
    shutil.rmtree(PACK)
os.makedirs(FILES)

MAX_SIZE = 5_000_000
SKIP_DIR = {"__pycache__", ".venv", "venv", "node_modules", ".git", "cells"}
notes = []

def copy_one(src, dest_rel):
    if not os.path.isfile(src):
        notes.append(f"MISSING {src}")
        return
    if os.path.getsize(src) > MAX_SIZE:
        notes.append(f"SKIPPED-TOO-BIG {src}")
        return
    dest = os.path.join(FILES, dest_rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(src, dest)

def copy_tree(src_dir, dest_rel, exts=None):
    if not os.path.isdir(src_dir):
        notes.append(f"MISSING-DIR {src_dir}")
        return
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR]
        for fn in files:
            if exts and os.path.splitext(fn)[1].lower() not in exts:
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, src_dir)
            copy_one(full, os.path.join(dest_rel, rel))

S = os.path.join(WS, "anychip-suite", "jobs")
P = os.path.join(WS, "anychip-probes")
R = os.path.join(P, "fp8-2000-run")

# census + layouts (the P0 scripts)
for f in ("s1_census_torch.py", "s2_recheck4096.py", "s3_ntwhy.py", "s1_timing_rerun.py"):
    copy_one(os.path.join(S, f), f"census-and-layouts/{f}")
# ISA / intrinsic rigs
for f in ("followup_isa.py", "followup_isa2.py", "followup_rig.py", "followup_rig2.py", "s1_verify_rig.py"):
    copy_one(os.path.join(S, f), f"isa-probes/{f}")
# memory / system
for f in ("s1_cliff_timing.py",):
    copy_one(os.path.join(S, f), f"memory-system/{f}")
for f in ("x3d_main.py", "x3d_placement.py", "x3d_diag.py", "x3d_validate_main.py",
          "assembled_pstate_discovery.py", "assembled_pstate_fnprobe.py",
          "assembled_pstate_fnprobe2.py", "assembled_pstate_hold.py",
          "assembled_pstate_power.py", "winners.py", "test_winners.py"):
    copy_one(os.path.join(P, f), f"memory-system/{f}")
# BLAS pick lane
copy_tree(os.path.join(P, "top5pick"), "blas-pick/top5pick")
for f in ("wave3-probes-results.md",):
    copy_one(os.path.join(P, f), f"blas-pick/{f}")
# FP8 hammer
copy_tree(os.path.join(P, "fp8-hammer"), "fp8-hammer",
          exts={".py", ".md", ".json", ".sh"})
# zero-blocked unblocking harnesses + emulation stack
copy_tree(os.path.join(R, "zero-blocked"), "zero-blocked")
# Vulkan lane
for f in ("fp16w.comp", "fp8w.comp", "coopmat_probe.c", "vk_lab.c", "vk_lab5.c",
          "ggml_mm_test.cpp", "igpu_host_fixed.c"):
    copy_one(os.path.join(S, f), f"vulkan/{f}")
copy_tree(os.path.join(P, "vulkan_batchA"), "vulkan/batchA")
# ledgers / results as data
LED = "ledgers-data"
for src, name in (
    (os.path.join(WS, "anychip-suite", "BATTERY-LOG.md"), "BATTERY-LOG.md"),
    (os.path.join(WS, "anychip-suite", "SETTLEMENT-gfx1201-substrate-entries.md"), "SETTLEMENT-gfx1201-substrate-entries.md"),
    (os.path.join(WS, "anychip-suite", "VALIDITY.md"), "VALIDITY.md"),
    (os.path.join(P, "WAVE2-LOG.md"), "WAVE2-LOG.md"),
    (os.path.join(P, "WAVE4-LOG.md"), "WAVE4-LOG.md"),
    (os.path.join(P, "fp8-hammer", "FP8-HAMMER-VERDICTS.md"), "FP8-HAMMER-VERDICTS.md"),
    (os.path.join(R, "WHY-PHASE-LOG.md"), "WHY-PHASE-LOG.md"),
    (os.path.join(R, "LEDGER.md"), "FP8-2000-LEDGER.md"),
    (os.path.join(R, "CAMPAIGN-LOG.md"), "FP8-2000-CAMPAIGN-LOG.md"),
):
    copy_one(src, f"{LED}/{name}")
import glob
for f in glob.glob(os.path.join(P, "RESULTS*.md")):
    copy_one(f, f"{LED}/cards/{os.path.basename(f)}")
for f in glob.glob(os.path.join(P, "wave4-*-results.md")):
    copy_one(f, f"{LED}/wave4/{os.path.basename(f)}")

# scrub literal home paths in staged copies
scrubbed = 0
for root, dirs, files in os.walk(FILES):
    for fn in files:
        p = os.path.join(root, fn)
        try:
            with open(p, "rb") as fh:
                data = fh.read()
            text = data.decode("utf-8", "ignore")
        except OSError:
            continue
        new = text.replace("~", "~").replace("~", "~")
        if new != text:
            with open(p, "w") as fh:
                fh.write(new)
            scrubbed += 1

# secret scan on staged tree
pat = re.compile(r"(password|passwd|bearer\s|sk-[A-Za-z0-9]{8}|api[_-]?key\s*=|://[^\s/]+:[^\s/]+@)", re.I)
hits = []
for root, dirs, files in os.walk(FILES):
    for fn in files:
        p = os.path.join(root, fn)
        try:
            with open(p, "rb") as fh:
                text = fh.read().decode("utf-8", "ignore")
        except OSError:
            continue
        m = pat.search(text)
        if m:
            hits.append((os.path.relpath(p, FILES), m.group(0)[:40]))

print("notes:", *notes, sep="\n  ")
print("scrubbed files:", scrubbed)
print("secret-scan hits:", hits if hits else "none")
n = sum(len(fs) for _, _, fs in os.walk(FILES))
print("staged files:", n)
