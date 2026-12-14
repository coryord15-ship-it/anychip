"""Local, GPU-free tests for the lib_adapters -> rocm_doctor wiring.

Run: python3 tests/test_doctor_adapters.py   (exit 0 = all pass)
Covers: known adapter allows its smoke, unknown adapter turns its smoke
UNKNOWN (never FAIL, never runs the binary), un-adapted modes always run,
probe_library with injected version/symbols, and a fake ROCm tree whose
.version file is read while missing .so files degrade to UNKNOWN.
"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rocm_doctor as doc

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

KNOWN_LT = {"status": doc.PASS, "handler": "hipblaslt-7x-preference",
            "evidence": "preference handle + HeuristicResult struct (ROCm >= 7.0)"}
UNKNOWN_LT = {"status": doc.UNKNOWN, "handler": None,
              "evidence": "version 7.2.4 matches hipblaslt-7x-preference but symbols missing: ['hipblasLtMatmulPreferenceCreate']"}


def test_doctor_adapters_end_to_end():
    # 1. dispatch: known -> run, unknown -> don't run, un-adapted -> run
    run_it, _ = doc.smoke_dispatch("lt", {"hipblaslt": KNOWN_LT})
    expect(run_it, "known hipblaslt adapter allows lt smoke")
    run_it, why = doc.smoke_dispatch("lt", {"hipblaslt": UNKNOWN_LT})
    expect(not run_it and "adapter unknown for hipblaslt" in why, "unknown hipblaslt adapter blocks lt smoke with reason")
    run_it, _ = doc.smoke_dispatch("blas", {"hipblaslt": UNKNOWN_LT})
    expect(run_it, "blas smoke has no adapter and always runs")
    run_it, _ = doc.smoke_dispatch("lt", None)
    expect(run_it, "adapters=None preserves pre-wiring behaviour (lt runs)")

    # 2. section_smokes honours the gate without invoking a binary for gated modes
    # exe/exe2 point at /bin/false: any mode that actually runs will FAIL,
    # so a gated mode returning UNKNOWN proves it was not run.
    adapters = {"hipblaslt": UNKNOWN_LT,
                "rocsparse": {"status": doc.UNKNOWN, "handler": None, "evidence": "no handler"},
                "miopen": {"status": doc.UNKNOWN, "handler": None, "evidence": "no handler"}}
    out = doc.section_smokes("/bin/false", "/bin/false", "gfx1201", adapters=adapters)
    expect(out["lt"]["status"] == doc.UNKNOWN, "gated lt smoke is UNKNOWN, not FAIL, and binary not run")
    expect(out["sparse"]["status"] == doc.UNKNOWN and out["miopen"]["status"] == doc.UNKNOWN,
           "gated sparse/miopen smokes are UNKNOWN")
    expect(out["blas"]["status"] == doc.FAIL, "un-gated blas smoke did run (false binary -> FAIL)")

    # 3. probe_library with injected version/symbols (no box, no GPU)
    v = doc.probe_library("/nonexistent", "hipblaslt", version="7.2.4",
                           symbols=["hipblasLtMatmulAlgoGetHeuristic", "hipblasLtMatmulPreferenceCreate"])
    expect(v["status"] == "known" and v["handler"] == "hipblaslt-7x-preference",
           "probe_library: 7.2.4 + required symbols -> known 7x handler")
    v = doc.probe_library("/nonexistent", "hipblaslt", version="7.2.4", symbols=[])
    expect(v["status"] == "unknown" and "symbols missing" in v["evidence"],
           "probe_library: missing symbols -> unknown, never a guess")
    v = doc.probe_library("/nonexistent", "rocsparse", version="not-a-version", symbols=["rocsparse_spmv"])
    expect(v["status"] == "unknown", "probe_library: unparseable version -> unknown")

    # 4. fake ROCm tree: version read from .info/version, missing .so -> UNKNOWN section
    root = tempfile.mkdtemp()
    os.makedirs(f"{root}/.info"); os.makedirs(f"{root}/lib")
    open(f"{root}/.info/version", "w").write("7.2.4\n")
    expect(doc.read_rocm_version(root) == "7.2.4", "read_rocm_version reads .info/version")
    sec = doc.section_adapters(root)
    expect(set(sec) == {"hipblaslt", "rocsparse", "miopen"}, "section_adapters covers all three libraries")
    expect(all(s["status"] == doc.UNKNOWN for s in sec.values()),
           "missing .so files -> all adapters UNKNOWN (no crash, no FAIL)")

    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_doctor_adapters_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
