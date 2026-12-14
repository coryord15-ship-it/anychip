"""Local, GPU-free tests for answers.py (config-file library locations).

Run: python3 tests/test_answers.py   (exit 0 = all pass)
the project owner's ruling (Dec 11, 2026): config-file answers only, never a prompt.
Covers: no file -> no answers; explicit file loads; checker layers retry
under a config-supplied install root and mark the provenance; a stale
answer stays UNKNOWN and says so; the doctor's adapter probe retries at
a config-supplied .so and marks the provenance in its evidence.
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import answers
import gfx_target_check2 as chk
import rocm_doctor as doc

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def test_answers_end_to_end():
    tmp = tempfile.mkdtemp()

    # 1. no answers anywhere -> empty, no behavior change
    expect(answers.load_answers(os.path.join(tmp, "nope.json")) == {},
           "missing answers file -> {}")
    expect(answers.answer_for({}, "rocblas") is None, "no answer -> None")
    expect(answers.install_root(None) is None, "install_root(None) -> None")

    # 2. fixture: empty stock install + side install carrying gfx1036 rocBLAS
    stock = os.path.join(tmp, "stock"); os.makedirs(stock)
    side = os.path.join(tmp, "side")
    os.makedirs(os.path.join(side, "lib", "rocblas", "library"))
    open(os.path.join(side, "lib", "rocblas", "library",
                      "Kernels.so-000-gfx1036.hsaco"), "w").close()
    os.makedirs(os.path.join(side, "lib", "rocsparse", "library"))
    open(os.path.join(side, "lib", "rocsparse", "library",
                      "rocsparse_gfx1036.dat"), "w").close()

    ans = {"libraries": {"rocblas": {"install": side},
                         "rocsparse": {"install": side}}}

    st, ev = chk.check_installed(stock, "gfx1036")
    expect(st == chk.UNKNOWN, "no answer: installed-rocblas UNKNOWN on empty stock")
    st, ev = chk.check_installed(stock, "gfx1036", ans)
    expect(st == chk.PASS and "user-supplied config" in ev,
           "answer: installed-rocblas PASS via config root, provenance marked")

    stale = {"libraries": {"rocblas": {"install": os.path.join(tmp, "gone")}}}
    st, ev = chk.check_installed(stock, "gfx1036", stale)
    expect(st == chk.UNKNOWN and "stale" in ev,
           "stale answer: stays UNKNOWN and says the answer is stale")

    st, ev = chk.check_libraries(stock, "gfx1036", ans)
    expect(st == chk.PASS and "user-supplied config" in ev and "rocsparse" in ev,
           "answer: libraries layer finds rocsparse via config root")

    # 3. explicit answers file loads through the standard loader
    afile = os.path.join(tmp, "library_answers.json")
    with open(afile, "w") as f:
        json.dump(ans, f)
    loaded = answers.load_answers(afile)
    expect(answers.answer_for(loaded, "rocblas") == {"install": side},
           "explicit answers file loads")

    # 4. doctor adapter probe: stock .so missing, config supplies a real file
    rocm = os.path.join(tmp, "rocm"); os.makedirs(os.path.join(rocm, "lib"))
    os.makedirs(os.path.join(rocm, ".info"))
    with open(os.path.join(rocm, ".info", "version"), "w") as f:
        f.write("7.2.4\n")
    some_so = "/lib/x86_64-linux-gnu/libc.so.6"
    doc._ANSWERS = {"libraries": {"rocsparse": {"path": some_so}}}
    v = doc.probe_library(rocm, "rocsparse")
    expect("user-supplied config" in v.get("evidence", ""),
           "doctor probe retries at config-supplied .so, provenance in evidence")
    doc._ANSWERS = {}
    v = doc.probe_library(rocm, "rocsparse")
    expect("user-supplied config" not in v.get("evidence", ""),
           "no answer: doctor probe evidence carries no config provenance")

    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_answers_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
