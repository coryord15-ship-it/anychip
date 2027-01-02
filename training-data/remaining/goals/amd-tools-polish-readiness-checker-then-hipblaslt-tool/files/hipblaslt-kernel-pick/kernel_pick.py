#!/usr/bin/env python3
"""kernel_pick.py - inspect which kernel hipBLASLt picks for a GEMM shape.

For a given FP16 GEMM shape (M, N, K) on gfx1201 (RX 9070 XT, ROCm 7.2.4),
prints the kernel hipBLASLt picks from the STOCK tables vs the CORRECTED
tables, and flags a bad stock pick with the measured TFLOPS from the
verified Dec 11, 2026 record.

This is an OFFLINE lookup against that verified record -- it does not call
the GPU and does not re-bench anything. The numbers below are the Dec 11
verified figures, not fresh measurements:

  * Sweep: full 128-shape screen, Dec 10 (425 candidates per shape).
    Worst shape M=1024 @ N=K=2048: stock default 45.6 TF, best 159.2 TF.
  * Final gate (job 20261211-022000-table-fix128): all 14 fixed shapes
    under the override land exactly on their verified winner ids.
  * Sustained warm re-check (job 20261211-023303-sweep-override2 +
    20261211-033013-warm-pass): 1024@2048 45.6 -> 150.5 TF sustained,
    1024@4096 83.5 -> 168.4 TF, 3712@2048 70.3 -> 145.0 TF.
  * Healthy control M=2048 @ N=K=4096: same pick (9e4f0100...) and 157 TF
    both ways (157.06 TF under the override).

Stock algo ids are printed only where the Dec 11 record actually recorded
one (1024@2048: a4500100...; control: 9e4f0100...). For the other shapes the
record kept the stock pick's SPEED, not its id -- this tool says so instead
of inventing an id.

Usage:
  kernel_pick.py --shape 1024,2048,2048
  kernel_pick.py --shape 1024,2048,2048 --json
  kernel_pick.py --list            # all 14 fixed shapes + control
  kernel_pick.py --shape 2048,4096,4096   # healthy control

Exit code 0 if the shape is known (fixed shape or control), 2 if the shape
is not in the verified record, 1 on bad input.
"""
import argparse
import json
import sys

# (M, N, K) -> verified record. N == K in every swept shape.
# stock_tf / best_tf: Dec 10 full sweep, sustained figures.
# winner_id: algo-id prefix of the verified winner (proof1201 default pick
# under the override, job 20261211-022000-table-fix128 final gate).
# winner_sol: Tensile solution number in the corrected table.
# override_tf: sustained warm TF under the override where a warm-pass
# number was recorded; None where only the short-burst gate pick was.
VERIFIED = {
    (128, 2048, 2048):  dict(winner_sol=87132, winner_id="5c540100", stock_tf=33.4, best_tf=50.8, override_tf=None, note="smallest shape; warm speed is a wash vs stock (31.79 vs 33.30 TF) -- pick is the sweep winner, no regression either way"),
    (256, 2048, 2048):  dict(winner_sol=85916, winner_id="9c4f0100", stock_tf=72.1, best_tf=105.7, override_tf=None),
    (512, 2048, 2048):  dict(winner_sol=85920, winner_id="a04f0100", stock_tf=108.4, best_tf=150.7, override_tf=None),
    (640, 2048, 2048):  dict(winner_sol=85967, winner_id="cf4f0100", stock_tf=73.0, best_tf=123.0, override_tf=115.28),
    (768, 2048, 2048):  dict(winner_sol=85976, winner_id="d84f0100", stock_tf=85.0, best_tf=144.1, override_tf=None),
    (896, 2048, 2048):  dict(winner_sol=85920, winner_id="a04f0100", stock_tf=85.7, best_tf=140.5, override_tf=130.34),
    (1024, 2048, 2048): dict(winner_sol=85920, winner_id="a04f0100", stock_tf=45.6, best_tf=159.2, override_tf=150.5, stock_id="a4500100", note="worst shape in the sweep"),
    (3712, 2048, 2048): dict(winner_sol=86007, winner_id="f74f0100", stock_tf=70.3, best_tf=150.7, override_tf=145.0, note="lone bad pick outside the small-M band"),
    (128, 4096, 4096):  dict(winner_sol=85986, winner_id="e24f0100", stock_tf=83.7, best_tf=125.4, override_tf=None),
    (256, 4096, 4096):  dict(winner_sol=85920, winner_id="a04f0100", stock_tf=84.0, best_tf=164.3, override_tf=None),
    (640, 4096, 4096):  dict(winner_sol=85989, winner_id="e54f0100", stock_tf=83.4, best_tf=154.5, override_tf=None),
    (768, 4096, 4096):  dict(winner_sol=86007, winner_id="f74f0100", stock_tf=89.5, best_tf=171.6, override_tf=None),
    (896, 4096, 4096):  dict(winner_sol=86007, winner_id="f74f0100", stock_tf=88.0, best_tf=154.0, override_tf=None),
    (1024, 4096, 4096): dict(winner_sol=86010, winner_id="fa4f0100", stock_tf=83.5, best_tf=163.6, override_tf=168.4),
}

# Healthy control: untouched by the override, same pick and speed both ways.
CONTROL = (2048, 4096, 4096)
CONTROL_REC = dict(winner_sol=None, winner_id="9e4f0100", stock_tf=157.0, best_tf=157.0, override_tf=157.06, stock_id="9e4f0100")

# Corrected table files (side copy, ~/hipblaslt-override/library):
#  * TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat
#    -- 13 entries added to its Matching table (4,612 -> 4,625 entries).
#  * TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat
#    -- 1 entry added to its own table (25 -> 26 entries): [128,2048,1,2048] -> 87132.
#    Cross-file references segfault libhipblaslt on load, so the 128@2048
#    entry lives in its home file's table, not the bias file's.
CORRECTED_FILES = [
    "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat",
    "TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat",
]


def inspect(shape):
    if shape == CONTROL:
        return {"shape": shape, "status": "CONTROL-HEALTHY",
                "stock": {"algo_id": CONTROL_REC["stock_id"], "tf": CONTROL_REC["stock_tf"]},
                "corrected": {"algo_id": CONTROL_REC["winner_id"], "tf": CONTROL_REC["override_tf"]},
                "verdict": "healthy control -- same pick, same speed, stock and override"}
    rec = VERIFIED.get(shape)
    if rec is None:
        return {"shape": shape, "status": "UNKNOWN",
                "verdict": "not in the verified Dec 11 record -- no claim made; "
                           "this tool only reports the 14 swept bad shapes + the control"}
    ratio = rec["best_tf"] / rec["stock_tf"]
    return {"shape": shape, "status": "BAD-PICK",
            "stock": {"algo_id": rec.get("stock_id"), "tf": rec["stock_tf"],
                      "note": None if rec.get("stock_id") else "stock algo id not recorded in the Dec 11 record -- only its speed was"},
            "corrected": {"algo_id": rec["winner_id"], "solution": rec["winner_sol"],
                          "tf_best": rec["best_tf"], "tf_override_sustained": rec["override_tf"]},
            "speedup_best_vs_stock": round(ratio, 2),
            "verdict": f"BAD PICK -- stock {rec['stock_tf']} TF, corrected winner {rec['best_tf']} TF ({ratio:.2f}x)"}


def render(r):
    m, n, k = r["shape"]
    print(f"SHAPE M={m} N={n} K={k}  (FP16, gfx1201)")
    print(f"  status: {r['status']}")
    if r["status"] == "UNKNOWN":
        print(f"  verdict: {r['verdict']}")
        return
    s, c = r["stock"], r["corrected"]
    print(f"  stock pick:     algo {s['algo_id'] or '(id not recorded)'}  {s['tf']} TF")
    if s.get("note"):
        print(f"    note: {s['note']}")
    if r["status"] == "CONTROL-HEALTHY":
        print(f"  corrected pick: algo {c['algo_id']}  {c['tf']} TF (sustained, override)")
    else:
        print(f"  corrected pick: algo {c['algo_id']}  (solution {c['solution']})  best {c['tf_best']} TF"
              + (f", sustained under override {c['tf_override_sustained']} TF" if c["tf_override_sustained"] else ""))
        print(f"  speedup: {r['speedup_best_vs_stock']}x (best vs stock)")
    print(f"  verdict: {r['verdict']}")


def main():
    ap = argparse.ArgumentParser(description="Inspect hipBLASLt kernel picks (offline, verified record)")
    ap.add_argument("--shape", help="M,N,K e.g. 1024,2048,2048")
    ap.add_argument("--list", action="store_true", help="print all 14 fixed shapes + control")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args()
    if a.list:
        rows = []
        for shape in sorted(VERIFIED):
            r = inspect(shape)
            rows.append(r)
            if a.json:
                continue
            render(r)
        r = inspect(CONTROL)
        rows.append(r)
        if not a.json:
            render(r)
        if a.json:
            print(json.dumps(rows, indent=1))
        return 0
    if not a.shape:
        ap.error("--shape M,N,K or --list is required")
    try:
        shape = tuple(int(x) for x in a.shape.split(","))
        assert len(shape) == 3
    except Exception:
        print(f"bad shape: {a.shape!r} (expected M,N,K)", file=sys.stderr)
        return 1
    r = inspect(shape)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        render(r)
    return 0 if r["status"] != "UNKNOWN" else 2


if __name__ == "__main__":
    sys.exit(main())
