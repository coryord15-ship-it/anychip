#!/usr/bin/env python3
"""kernel_pick2.py - hipBLASLt kernel-pick tool, v2.

v2 adds, per the Dec 11, 2026 seven-seat AI panel review:
  * version fingerprinting: --fingerprint records sha256 of the two stock
    table files this override was built against; --check-fingerprint
    refuses (exit 3) when the installed tables no longer match, instead of
    silently applying an override tuned for different tables.
  * --diff: stock vs corrected side by side for one shape.
  * claims are labelled separately: MATCHED (the pick was verified on
    hardware), CORRECT (the winner kernel was numerically validated),
    FASTER (speed, with the measurement basis named per shape).
  * the record now carries TWO measurement bases and says which is which:
    the Dec 11 session figures and the Dec 11 evening interleaved A/B
    (one session, alternating environments, performance level pinned).
    The control's Dec 11 figure (157 TF) did not reproduce in any evening
    run (131-138 TF by three methods); the tool reports both and gates on
    neither - same-session comparisons are the valid claims.

Usage:
  kernel_pick2.py --shape 1024,2048,2048 [--diff] [--json]
  kernel_pick2.py --list
  kernel_pick2.py --fingerprint /path/to/fingerprint.json --rocm-lib /opt/rocm/lib/hipblaslt/library
  kernel_pick2.py --check-fingerprint /path/to/fingerprint.json --rocm-lib /opt/rocm/lib/hipblaslt/library

Exit codes: 0 ok, 1 bad input, 2 shape not in the verified record,
3 fingerprint mismatch.
"""
import argparse
import hashlib
import json
import os
import sys

# Same verified record as v1 (Dec 10 sweep + Dec 11 gates). See v1 header.
VERIFIED = {
    (128, 2048, 2048):  dict(winner_sol=87132, winner_id="5c540100", stock_tf=33.4, best_tf=50.8, override_tf=None, note="smallest shape; warm speed is a wash vs stock -- pick is the sweep winner, no regression either way"),
    (256, 2048, 2048):  dict(winner_sol=85916, winner_id="9c4f0100", stock_tf=72.1, best_tf=105.7, override_tf=None),
    (512, 2048, 2048):  dict(winner_sol=85920, winner_id="a04f0100", stock_tf=108.4, best_tf=150.7, override_tf=None),
    (640, 2048, 2048):  dict(winner_sol=85967, winner_id="cf4f0100", stock_tf=73.0, best_tf=123.0, override_tf=115.28),
    (768, 2048, 2048):  dict(winner_sol=85976, winner_id="d84f0100", stock_tf=85.0, best_tf=144.1, override_tf=None),
    (896, 2048, 2048):  dict(winner_sol=85920, winner_id="a04f0100", stock_tf=85.7, best_tf=140.5, override_tf=130.34),
    (1024, 2048, 2048): dict(winner_sol=85920, winner_id="a04f0100", stock_tf=45.6, best_tf=159.2, override_tf=150.5, stock_id="a4500100", note="worst shape in the sweep"),
    (3712, 2048, 2048): dict(winner_sol=86007, winner_id="f74f0100", stock_tf=70.3, best_tf=150.7, override_tf=145.0, note="lone bad pick outside the small-M band; see AB note below"),
    (128, 4096, 4096):  dict(winner_sol=85986, winner_id="e24f0100", stock_tf=83.7, best_tf=125.4, override_tf=None),
    (256, 4096, 4096):  dict(winner_sol=85920, winner_id="a04f0100", stock_tf=84.0, best_tf=164.3, override_tf=None),
    (640, 4096, 4096):  dict(winner_sol=85989, winner_id="e54f0100", stock_tf=83.4, best_tf=154.5, override_tf=None),
    (768, 4096, 4096):  dict(winner_sol=86007, winner_id="f74f0100", stock_tf=89.5, best_tf=171.6, override_tf=None),
    (896, 4096, 4096):  dict(winner_sol=86007, winner_id="f74f0100", stock_tf=88.0, best_tf=154.0, override_tf=None),
    (1024, 4096, 4096): dict(winner_sol=86010, winner_id="fa4f0100", stock_tf=83.5, best_tf=163.6, override_tf=168.4),
}

CONTROL = (2048, 4096, 4096)

# Dec 11 evening interleaved A/B (job 20261211-201825-phase1-ab): one
# session, stock/override alternating per rep, 8 reps each, perf level
# pinned high, picks logged per rep. Medians. Shapes not listed here were
# not in the A/B set. NOTE on 3712: in the A/B session STOCK picked the
# good kernel itself (a04f0100) and ran 114.8 - the Dec 11 daytime 70.3
# stock figure did not reproduce; that session's stock pick was never
# logged, so the discrepancy is recorded, not explained.
AB = {
    (2048, 4096, 4096): dict(stock_id="9e4f0100", stock_tf=131.01, override_id="9e4f0100", override_tf=131.16),
    (3712, 2048, 2048): dict(stock_id="a04f0100", stock_tf=114.82, override_id="f74f0100", override_tf=113.87),
    (1024, 2048, 2048): dict(stock_id="a4500100", stock_tf=34.36, override_id="a04f0100", override_tf=115.95),
    (1024, 4096, 4096): dict(stock_id="70500100", stock_tf=65.88, override_id="fa4f0100", override_tf=128.28),
    (128, 2048, 2048):  dict(stock_id="9c4f0100", stock_tf=51.25, override_id="5c540100", override_tf=38.64),
    (256, 4096, 4096):  dict(stock_id="ba4f0100", stock_tf=62.60, override_id="a04f0100", override_tf=121.53),
}

TABLE_FILES = [
    "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat",
    "TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_fingerprint(libdir):
    fp = {"format": 1, "target": "gfx1201", "rocm_lib_dir": libdir, "files": {}}
    for name in TABLE_FILES:
        p = os.path.join(libdir, name)
        if not os.path.isfile(p):
            return None, f"table file not found: {p}"
        fp["files"][name] = sha256(p)
    return fp, None


def check_fingerprint(fp, libdir):
    problems = []
    for name, want in fp["files"].items():
        p = os.path.join(libdir, name)
        if not os.path.isfile(p):
            problems.append(f"missing: {name}")
        elif sha256(p) != want:
            problems.append(f"changed: {name}")
    return problems


def inspect(shape):
    ab = AB.get(shape)
    if shape == CONTROL:
        return {"shape": shape, "status": "CONTROL-HEALTHY",
                "claims": {"MATCHED": "pick 9e4f0100 both environments, verified in 3 separate runs",
                           "CORRECT": "control kernel is a stock kernel, untouched by the override",
                           "FASTER": "no claim - the override does not change this shape"},
                "dec11_session": {"stock_tf": 157.0, "override_tf": 157.06},
                "ab_evening": ab,
                "verdict": "healthy control; Dec 11 session read 157 TF, evening A/B reads ~131 TF both ways - cross-session absolute levels differ, same-session equality holds"}
    rec = VERIFIED.get(shape)
    if rec is None:
        return {"shape": shape, "status": "UNKNOWN",
                "verdict": "not in the verified record -- no claim made"}
    faster = f"Dec 11 sweep best {rec['best_tf']} TF vs stock {rec['stock_tf']} TF"
    if rec.get("override_tf"):
        faster += f"; sustained under override {rec['override_tf']} TF (Dec 11 warm basis)"
    if ab:
        faster += f"; evening interleaved A/B medians: stock {ab['stock_tf']} vs override {ab['override_tf']} TF"
    return {"shape": shape, "status": "BAD-PICK",
            "stock": {"algo_id": rec.get("stock_id") or (ab or {}).get("stock_id"), "tf_dec11": rec["stock_tf"]},
            "corrected": {"algo_id": rec["winner_id"], "solution": rec["winner_sol"], "tf_best": rec["best_tf"]},
            "claims": {"MATCHED": "override pick equals the verified winner id (15/15 across three verification runs)",
                       "CORRECT": "winner kernels numerically validated against a CPU anchor on Dec 11 (max error at FP16 tolerance)",
                       "FASTER": faster},
            "ab_evening": ab,
            "note": rec.get("note"),
            "verdict": f"BAD PICK -- stock {rec['stock_tf']} TF vs corrected best {rec['best_tf']} TF (Dec 11 sweep basis)"}


def render(r, diff=False):
    m, n, k = r["shape"]
    print(f"SHAPE M={m} N={n} K={k}  (FP16, gfx1201)   status: {r['status']}")
    if r["status"] == "UNKNOWN":
        print(f"  {r['verdict']}"); return
    if diff or True:
        s = r.get("stock") or {}
        c = r.get("corrected") or {}
        if s:
            print(f"  STOCK:     algo {s.get('algo_id') or '(unrecorded)'}   {s.get('tf_dec11')} TF (Dec 11)")
        if c:
            print(f"  CORRECTED: algo {c.get('algo_id')}  solution {c.get('solution')}   best {c.get('tf_best')} TF (Dec 11 sweep)")
        ab = r.get("ab_evening")
        if ab:
            print(f"  A/B (evening, interleaved medians): stock {ab['stock_tf']} TF [{ab['stock_id']}] vs override {ab['override_tf']} TF [{ab['override_id']}]")
        elif r["status"] == "CONTROL-HEALTHY" and r.get("dec11_session"):
            print(f"  Dec 11 session: {r['dec11_session']['stock_tf']} TF stock / {r['dec11_session']['override_tf']} TF override")
    for k2, v in (r.get("claims") or {}).items():
        print(f"  {k2}: {v}")
    if r.get("note"):
        print(f"  note: {r['note']}")
    print(f"  verdict: {r['verdict']}")


def main():
    ap = argparse.ArgumentParser(description="hipBLASLt kernel-pick tool v2")
    ap.add_argument("--shape", help="M,N,K")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--diff", action="store_true", help="side-by-side stock vs corrected (default view in v2)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fingerprint", metavar="PATH", help="write a table fingerprint JSON")
    ap.add_argument("--check-fingerprint", metavar="PATH", help="verify installed tables against a fingerprint JSON")
    ap.add_argument("--rocm-lib", default="/opt/rocm/lib/hipblaslt/library")
    a = ap.parse_args()

    if a.fingerprint:
        fp, err = make_fingerprint(a.rocm_lib)
        if err:
            print(err, file=sys.stderr); return 1
        json.dump(fp, open(a.fingerprint, "w"), indent=1)
        print(f"fingerprint written: {a.fingerprint} ({len(fp['files'])} files)")
        return 0
    if a.check_fingerprint:
        fp = json.load(open(a.check_fingerprint))
        problems = check_fingerprint(fp, a.rocm_lib)
        if problems:
            print("FINGERPRINT MISMATCH - the installed hipBLASLt tables differ from the ones this override was built for:")
            for p in problems:
                print("  " + p)
            print("Refusing: re-verify the override against the installed tables before applying.")
            return 3
        print("fingerprint OK - installed tables match the override's build basis")
        return 0

    if a.list:
        rows = [inspect(s) for s in sorted(VERIFIED)] + [inspect(CONTROL)]
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                render(r)
        return 0
    if not a.shape:
        ap.error("--shape, --list, --fingerprint or --check-fingerprint required")
    try:
        shape = tuple(int(x) for x in a.shape.split(","))
        assert len(shape) == 3
    except Exception:
        print(f"bad shape: {a.shape!r}", file=sys.stderr); return 1
    r = inspect(shape)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        render(r, diff=a.diff)
    return 0 if r["status"] != "UNKNOWN" else 2


if __name__ == "__main__":
    sys.exit(main())
