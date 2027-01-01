#!/usr/bin/env python3
"""conductor.py - the one tool you point at a card.

the project owner's spec (Dec 11, 2026): point it at a brand-new card and it builds
everything from scratch - through probing and listing, watching and
talking. The stages already exist as separate tools; the conductor is
the brain that runs them in order and narrates:

  SURVEY   doctor + checker: what is this card, what ships for it,
           what is missing (listing)
  WATCH    clocks/thermals baseline before anything leans on the card
  BUILD    for every library ABSENT for this target: stage the
           from-source build (lib_build) - detection alone is half a tool
  PROBE    detector: coarse grid from the card's own profile, then zoom
           where the card misses its own roofline (probing)
  VERIFY   every build gets proven by a real probe run, never a glance
  REPORT   plain-language narration of what was found, built, and proven
           (talking)

The conductor decides and narrates CPU-side. Box execution of each stage
stays a GPU window (builds and probes unload models); the decision logic
- what runs, in what order, and what the tool SAYS about it - lives here
and is fully tested.

After bring-up, the all-format battery is scheduled by
battery_scheduler.py (staged order: validity/census, pilot, value-per-time
full runs, deepest cells last). The conductor still owns card bring-up;
the battery scheduler owns the measurement grid.

Dossier JSON: {"name": ..., "target": "gfxXXXX",
               "spec": {bw_gbs, ic_mb, peaks_tf{...}},
               "libraries": {"hipblaslt": "present|absent",
                             "rocblas": "present|absent"}}
"""
import argparse
import json
import sys

import detector
import lib_build


def decide(dossier):
    """Ordered stage list for this card. Each stage: {stage, what, tool}."""
    name, target = dossier["name"], dossier["target"]
    libs = dossier.get("libraries", {})
    stages = [
        {"stage": "survey", "tool": "rocm_doctor.py + gfx_target_check2.py",
         "what": f"list what {name} ({target}) is and what ROCm ships for it"},
        {"stage": "watch", "tool": "rocm_doctor.py (clocks section)",
         "what": "baseline clocks, power, temperature before any load"},
    ]
    absent = [lib for lib, state in sorted(libs.items()) if state == "absent"]
    for lib in absent:
        plan = lib_build.plan_build(lib, target)
        stages.append({"stage": "build", "tool": "lib_build.py",
                       "library": lib, "proven_pattern": plan["proven_pattern"],
                       "what": f"{lib} is ABSENT for {target} - stage the from-source "
                               f"build ({len(plan['steps'])} steps, donor "
                               f"{'proven' if plan['proven_pattern'] else 'UNPROVEN'})"})
    present = [lib for lib, state in sorted(libs.items()) if state == "present"]
    probe_libs = present + [f"{lib} (after its build verifies)" for lib in absent]
    for lib in probe_libs:
        stages.append({"stage": "probe", "tool": "detector.py",
                       "library": lib,
                       "what": f"detector sweep via {lib}: coarse grid from {name}'s own "
                               "profile, zoom where it misses its roofline"})
    stages.append({"stage": "report", "tool": "conductor.py",
                   "what": "narrate findings, builds, and verdicts in plain language"})
    return stages


def narrate(dossier, stages):
    """What the tool says out loud, one line per stage, in order."""
    lines = [f"Pointed at {dossier['name']} ({dossier['target']}). "
             f"{len(stages)} stages planned."]
    for s in stages:
        lines.append(f"[{s['stage']}] {s['what']}")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Plan a full card bring-up run")
    ap.add_argument("--dossier", required=True, help="card dossier JSON")
    a = ap.parse_args()
    dossier = json.load(open(a.dossier))
    stages = decide(dossier)
    for line in narrate(dossier, stages):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
