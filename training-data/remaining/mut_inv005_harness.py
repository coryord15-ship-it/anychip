#!/usr/bin/env python3
"""M5-INV-005 mutation harness. Runs ONLY in the private copy at
~/workspace/mut_b4_w4_inv005/ — NEVER touches the shared tree.
Writes ~/workspace/mut_b4_w4_inv005.DONE on completion.
"""
import os, subprocess, sys, shutil

MUT = os.path.expanduser("~/workspace/mut_b4_w4_inv005")
SRC = os.path.join(MUT, "cloud-output")
BLD = os.path.join(SRC, "build-mut")
TEST = os.path.join(BLD, "m5_inv_005_test")

# (name, relpath, old, new) — each `old` must occur exactly once.
MUTANTS = [
    ("M1_dark_threshold_inverted",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "} else if (in.avgLuminance[t] < kDarkThreshold) {",
     "} else if (in.avgLuminance[t] > kDarkThreshold) {"),
    ("M2_covered_check_removed",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "if (in.covered[t] != 0) {",
     "if (false) { // MUT"),
    ("M3_unlit_check_removed",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "} else if (in.maxLuminance[t] < kUnlitThreshold) {",
     "} else if (false) { // MUT"),
    ("M4_fast_boundary_ge",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "} else if (speed > kFastThresholdPx) {",
     "} else if (speed >= kFastThresholdPx) { // MUT"),
    ("M5_int8_never_selected",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "prec = m_int8Capable ? Precision::INT8 : Precision::FP16;",
     "prec = Precision::FP16; // MUT"),
    ("M6_velocity_flag_ignored",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "const bool velOn = VelocityEnabled();",
     "const bool velOn = true; // MUT"),
    ("M7_darkness_flag_ignored",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "const bool darkOn = DarknessEnabled();",
     "const bool darkOn = true; // MUT"),
    ("M8_cost_coarse4x4_wrong",
     "cloud-output/engine/render/percgate/percgate.cpp",
     "0.0625,  // Coarse4x4: 1/16 the shade invocations",
     "0.25,    // MUT"),
    ("M9_flip_returns_zero",
     "cloud-output/engine/render/percgate/flip_analog.cpp",
     "return sum / (double)n;",
     "return 0.0; // MUT"),
    ("M10_skip_fills_white",
     "cloud-output/engine/render/percgate/gate_apply.cpp",
     "const f32 q0 = Quantize(0.0f, dec.precision);",
     "const f32 q0 = Quantize(1.0f, dec.precision); // MUT"),
]

def run(cmd, cwd=MUT, timeout=600):
    r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True,
                       text=True, timeout=timeout)
    return r.returncode

def main():
    assert os.path.isdir(MUT), "private copy missing: " + MUT
    # Baseline configure + build + test (unmutated) must be green first.
    print("== baseline configure ==", flush=True)
    rc = run(f"cmake -S {SRC} -B {BLD} -DCMAKE_BUILD_TYPE=Debug")
    assert rc == 0, "baseline cmake failed"
    print("== baseline build ==", flush=True)
    rc = run(f"cmake --build {BLD} --target m5_inv_005_test -j$(nproc)")
    assert rc == 0, "baseline build failed"
    print("== baseline test ==", flush=True)
    rc = run(TEST)
    assert rc == 0, "baseline test not green — aborting mutation"

    results = []
    for name, rel, old, new in MUTANTS:
        path = os.path.join(MUT, rel)
        src = open(path).read()
        assert src.count(old) == 1, f"{name}: pattern occurs {src.count(old)}x"
        open(path, "w").write(src.replace(old, new))
        brc = run(f"cmake --build {BLD} --target m5_inv_005_test -j$(nproc)")
        if brc != 0:
            verdict = "KILLED(build-break)"
        else:
            trc = run(TEST)
            verdict = "KILLED" if trc != 0 else "SURVIVED"
        results.append((name, verdict))
        print(f"{name}: {verdict}", flush=True)
        # revert
        src = open(path).read()
        assert src.count(new) == 1, f"{name}: revert pattern missing"
        open(path, "w").write(src.replace(new, old))

    # Verify the tree is back to pristine (no MUT markers).
    r = subprocess.run(["grep", "-rn", "// MUT", os.path.join(MUT, "cloud-output/engine"),
                        os.path.join(MUT, "cloud-output/tests")],
                       capture_output=True, text=True)
    assert r.returncode != 0, "MUT markers left behind!"

    killed = sum(1 for _, v in results if v.startswith("KILLED"))
    total = len(results)
    with open(os.path.expanduser("~/workspace/mut_b4_w4_inv005.DONE"), "w") as f:
        f.write(f"mutations: {killed}/{total} killed\n")
        for name, v in results:
            f.write(f"{name}: {v}\n")
    print(f"== {killed}/{total} killed ==", flush=True)
    for name, v in results:
        print(f"  {name}: {v}")

if __name__ == "__main__":
    sys.exit(main())
