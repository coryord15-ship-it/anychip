"""Standalone verification harness for the #193658 guard fix.

Runs the exact scenarios of the two new repo unit tests against whichever
version of torch._inductor.runtime.{coordinate_descent_tuner,benchmarking}
is currently importable (patched overlay or wheel original), using a
minimal stand-in for triton.Config (the tuner only touches .kwargs,
.num_warps, .num_stages). The repo test files themselves need a full
triton install to collect; this harness exercises the same code paths.

Usage: python verify_harness.py
Exit code 0 iff every scenario behaves the patched way.
"""
import sys
from types import SimpleNamespace


def make_config(xblock):
    return SimpleNamespace(kwargs={"XBLOCK": xblock}, num_warps=4, num_stages=1)


def main():
    failures = []

    from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner

    baseline = make_config(16)

    def zero_func(config):
        return 1.0 if config.kwargs["XBLOCK"] == 16 else 0.0

    def negative_func(config):
        return 1.0 if config.kwargs["XBLOCK"] == 16 else -0.5

    for name, func in (("zero", zero_func), ("negative", negative_func)):
        for meta in ({}, {"coordinate_descent_check_all_directions": True}):
            tuner = CoordescTuner(size_hints={"x": 2**20}, inductor_meta=meta)
            try:
                best = tuner.autotune(func, baseline)
                ok = best.kwargs["XBLOCK"] == 16
                detail = f"best XBLOCK={best.kwargs['XBLOCK']}"
            except Exception as e:
                ok = False
                detail = f"raised {type(e).__name__}: {e}"
            print(f"tuner {name} meta={bool(meta)}: {'PASS' if ok else 'FAIL'} ({detail})")
            if not ok:
                failures.append(f"tuner-{name}-{bool(meta)}")

    # Positive control: a genuinely faster positive timing must still win.
    def positive_func(config):
        return {16: 2.0, 32: 1.0}.get(config.kwargs["XBLOCK"], 3.0)

    tuner = CoordescTuner(size_hints={"x": 2**20})
    try:
        best = tuner.autotune(positive_func, baseline)
        ok = best.kwargs["XBLOCK"] == 32
        detail = f"best XBLOCK={best.kwargs['XBLOCK']}"
    except Exception as e:
        ok = False
        detail = f"raised {type(e).__name__}: {e}"
    print(f"tuner positive-control: {'PASS' if ok else 'FAIL'} ({detail})")
    if not ok:
        failures.append("tuner-positive-control")

    from torch._inductor.runtime.benchmarking import InductorBenchmarker

    class FakeEvent:
        def __init__(self, timing):
            self._timing = timing

        def elapsed_time(self, _other):
            return self._timing

    def pairs(timings):
        return [(FakeEvent(t), FakeEvent(0.0)) for t in timings]

    benchmarker = InductorBenchmarker()
    cases = [
        ([-1.0, 0.5, 0.25], 0.25),
        ([0.0, 0.5, 0.25], 0.25),
        ([0.0, 0.0], 0.0),
        ([-2.0, -1.0], float("inf")),
    ]
    for timings, expected in cases:
        got = benchmarker.get_event_pairs_min_timing(pairs(timings))
        ok = got == expected
        print(f"benchmarking {timings}: {'PASS' if ok else 'FAIL'} (got {got}, want {expected})")
        if not ok:
            failures.append(f"bench-{timings}")

    print("RESULT:", "ALL PASS" if not failures else f"FAILURES: {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
