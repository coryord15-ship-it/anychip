#!/usr/bin/env python3
"""lib_build.py - the builder stage: if the library doesn't exist, build it.

the project owner's ruling (Dec 11, 2026): detection alone is half a tool. When the
checker/detector finds a math library ABSENT for a target - no Tensile
table, no kernels - the tool stages the from-source build, following the
pattern proven three times on this box:

  rocBLAS gfx1010   (Dec 10) stock LLVM, in-tree navi10 logic, side prefix
  rocBLAS gfx1036   (Dec 11) navi21 logic adapted, side prefix, exact SGEMM
  hipBLASLt gfx1310 (Dec 11) staging LLVM, navi31 logic adapted, PR #17721

The pattern, every time: confirm the absence precisely -> pick the donor
arch (nearest sibling whose logic ships) -> patch target lists + Tensile
arch tables (toolchain tree only, upstream sources stay clean) -> build
into a SIDE prefix (stock ROCm untouched) -> verify the install tree
holds the target's library files AND a real probe runs on them.

This module emits that plan as ordered, evidence-carrying steps. It does
not run the build: a build is a GPU-box window and stays the project owner's tap.
Where no proven pattern exists, the plan says so and starts with
research steps instead of inventing a recipe.

Usage: lib_build.py --library hipblaslt --target gfx1010 [--json]
"""
import argparse
import json
import sys

# What stock ROCm 7.2.4 is missing the file FOR, per library: the artifact
# whose absence the checker/detector proves, and the verify artifact.
ARTIFACTS = {
    "hipblaslt": {"missing": "lib/hipblaslt/library/TensileLibrary_lazy_{target}.dat",
                  "verify": "the lazy Tensile table for {target} exists in the side prefix "
                            "and the detector probe measures >0 shapes on it"},
    "rocblas": {"missing": "lib/rocblas/library/TensileLibrary_lazy_{target}.dat",
                "verify": "the rocblas Tensile library for {target} exists in the side prefix "
                          "and an SGEMM probe verifies exact against a CPU anchor"},
}

# Proven donor choices from the three builds. A target not listed here has
# NO proven donor: the plan must select one at staging time from the
# install tree (nearest arch with shipped logic) and say that out loud.
DONORS = {
    ("rocblas", "gfx1010"): ("navi10 (in-tree, native)", "stock ROCm LLVM"),
    ("rocblas", "gfx1036"): ("navi21 logic adapted to the iGPU device id", "stock ROCm LLVM"),
    ("rocblas", "gfx1310"): ("navi31 logic adapted", "staging LLVM (clang 24, amd-staging)"),
    ("hipblaslt", "gfx1310"): ("navi31-class logic adapted", "staging LLVM (clang 24, amd-staging)"),
}


def plan_build(library, target):
    if library not in ARTIFACTS:
        return {"library": library, "target": target, "proven_pattern": False,
                "steps": [{"kind": "research",
                           "what": f"no pattern on file for {library}: research its build "
                                   "system and target support before staging anything"}]}
    art = ARTIFACTS[library]
    donor, toolchain = DONORS.get((library, target),
                                  ("UNPROVEN - select at staging time: nearest arch with "
                                   "shipped logic in the install tree", "stock ROCm LLVM "
                                   "(staging LLVM only if the target postdates the stock "
                                   "toolchain, as gfx1310 did)"))
    steps = [
        {"kind": "confirm-absence",
         "what": f"prove the absence: {art['missing'].format(target=target)} is missing "
                 "from the stock install (checker hipblaslt-tables / rocblas layers, "
                 "or the probe's own load error)"},
        {"kind": "select-donor", "what": f"donor logic: {donor}"},
        {"kind": "patch",
         "what": f"add {target} to the {library} target lists and Tensile supported-arch "
                 "tables; adapt the donor asm logic directory; patch ONLY the toolchain/"
                 "worktree copies - upstream sources stay git-clean"},
        {"kind": "toolchain", "what": f"assembler toolchain: {toolchain}. Tensile's probe "
                 "takes its clang from ROCM_PATH - point it at the chosen toolchain root "
                 "or every target probe fails silently"},
        {"kind": "build",
         "what": f"build {library} for {target} into a SIDE prefix "
                 f"(~/<lib>-{target}-install); stock /opt/rocm is never modified. "
                 "Long builds split across resume-friendly jobs (agent cap 7200 s)"},
        {"kind": "verify", "what": art["verify"].format(target=target)},
    ]
    return {"library": library, "target": target,
            "proven_pattern": (library, target) in DONORS, "steps": steps}


def main():
    ap = argparse.ArgumentParser(description="Stage a from-source library build plan")
    ap.add_argument("--library", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    plan = plan_build(a.library, a.target)
    if a.json:
        print(json.dumps(plan, indent=1))
    else:
        print(f"{a.library} for {a.target} - proven pattern: {plan['proven_pattern']}")
        for i, s in enumerate(plan["steps"], 1):
            print(f"{i}. [{s['kind']}] {s['what']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
