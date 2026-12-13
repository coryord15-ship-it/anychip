#!/usr/bin/env python3
"""gemm_predict.py - roofline prediction for GEMM shapes on gfx1201.

Answers, for ANY shape and dtype - including ones never swept or benched -
"what should a good kernel pick bring to the table?" so an unseen shape
can be triaged before anyone spends sweep time on it:

  predicted achievable TF band = efficiency band x roofline TF
  roofline TF = min(compute roof, bandwidth roof)
    compute roof   = card peak TF for the dtype
    bandwidth roof = 2*M*N*K / min-traffic-bytes * memory bandwidth
  min traffic = read A + read B once, write C once (perfect reuse bound)

Efficiency band 0.60-0.88 of roofline, calibrated on the Dec 10-11, 2026
record (see --calibrate). Working sets that fit the 64 MB Infinity Cache
are priced at a calibrated effective IC bandwidth, not DRAM bandwidth -
two record winners beat the DRAM roofline outright, which is what exposed
the missing tier. Shapes under ~4 GFLOP are launch/tail dominated:
roofline overestimates them and the tool says so instead of classifying.
Bands are triage, not verdicts - the scanner confirms with a real sweep.

Card constants (RX 9070 XT / gfx1201) with sources:
  memory bandwidth 640 GB/s        PUBLISHED (GDDR6 20 Gbps, 256-bit)
  FP16/BF16 matrix peak 194 TF     DERIVED (64 CU x 1024 FLOP/clk WMMA x
                                   2.97 GHz boost) - consistent with the
                                   best measured 171.6 TF = 0.88 of roof
  FP8 matrix peak 389 TF           DERIVED (2x FP16 rate, RDNA4 WMMA)
  INT8 peak 389 TF                 DERIVED (2x FP16 rate)
  FP32 peak 48.7 TF                DERIVED (64 CU x 256 FLOP/clk x 2.97 GHz)
  TF32: no dedicated tensor path in hipBLASLt on RDNA4 - priced as FP32
                                   (ASSUMPTION, labelled)

Usage:
  gemm_predict.py --shape 1024,2048,2048 [--dtype fp16] [--measured 45.6]
  gemm_predict.py --calibrate     # check the model against the record
"""
import argparse
import sys

CARD = {
    "bw_gbs": 640.0,
    "ic_mb": 64.0,        # Infinity Cache size, PUBLISHED for RX 9070 XT
    "ic_bw_gbs": 1600.0,  # effective IC bandwidth, CALIBRATED from the record
                          # (two IC-resident winners imply >= ~1.1 TB/s)
    "peaks_tf": {"fp16": 194.0, "bf16": 194.0, "fp8": 389.0, "int8": 389.0,
                 "fp32": 48.7, "tf32": 48.7},
    "in_bytes": {"fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "fp32": 4, "tf32": 4},
    "out_bytes": {"fp16": 4, "bf16": 4, "fp8": 4, "int8": 4, "fp32": 4, "tf32": 4},  # fp32 accumulate
}
EFF_LO, EFF_HI = 0.60, 0.88
BAD_BELOW = 0.45
SMALL_FLOPS = 4e9  # below this, launch/tail effects dominate and roofline overestimates

RECORD = {  # (M,N,K) -> (stock_tf, best_tf) Dec 10-11 verified record, fp16
    (128, 2048, 2048): (33.4, 50.8), (256, 2048, 2048): (72.1, 105.7),
    (512, 2048, 2048): (108.4, 150.7), (640, 2048, 2048): (73.0, 123.0),
    (768, 2048, 2048): (85.0, 144.1), (896, 2048, 2048): (85.7, 140.5),
    (1024, 2048, 2048): (45.6, 159.2), (3712, 2048, 2048): (70.3, 150.7),
    (128, 4096, 4096): (83.7, 125.4), (256, 4096, 4096): (84.0, 164.3),
    (640, 4096, 4096): (83.4, 154.5), (768, 4096, 4096): (89.5, 171.6),
    (896, 4096, 4096): (88.0, 154.0), (1024, 4096, 4096): (83.5, 163.6),
    (2048, 4096, 4096): (157.0, 157.0),
}


def predict(m, n, k, dtype="fp16", card=None):
    card = CARD if card is None else card
    flops = 2.0 * m * n * k
    ib, ob = card["in_bytes"][dtype], card["out_bytes"][dtype]
    traffic = (m * k + k * n) * ib + m * n * ob
    t_compute = flops / (card["peaks_tf"][dtype] * 1e12)
    ic_resident = traffic <= card["ic_mb"] * 1e6
    bw = card["ic_bw_gbs"] if ic_resident else card["bw_gbs"]
    t_memory = traffic / (bw * 1e9)
    roof_tf = flops / max(t_compute, t_memory) / 1e12
    bound = "compute" if t_compute >= t_memory else ("memory-IC" if ic_resident else "memory-DRAM")
    return {"roof_tf": roof_tf, "bound": bound,
            "band": (EFF_LO * roof_tf, EFF_HI * roof_tf),
            "traffic_mb": traffic / 1e6, "small": flops < SMALL_FLOPS}


def classify(measured_tf, roof_tf, small=False):
    r = measured_tf / roof_tf
    if small:
        return f"SMALL SHAPE ({r:.2f} of roofline) - roofline overestimates here; classify by direct probe, not prediction"
    if r >= EFF_LO:
        return f"HEALTHY ({r:.2f} of roofline)"
    if r >= BAD_BELOW:
        return f"SUSPECT ({r:.2f} of roofline - below the winner band, above bad-pick territory)"
    return f"BAD PICK LIKELY ({r:.2f} of roofline)"


def main():
    ap = argparse.ArgumentParser(description="Roofline prediction for GEMM shapes (gfx1201)")
    ap.add_argument("--shape", help="M,N,K")
    ap.add_argument("--dtype", default="fp16", choices=list(CARD["peaks_tf"]))
    ap.add_argument("--measured", type=float, default=None, help="a measured TF to classify")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    if a.calibrate:
        print("shape                roof    stock  stock/roof   best  best/roof")
        ok = True
        for (m, n, k), (stock, best) in sorted(RECORD.items()):
            p = predict(m, n, k)
            sr, br = stock / p["roof_tf"], best / p["roof_tf"]
            flag = ""
            if p["small"]:
                flag = "  (small shape - caveat, not scored)"; sr = br = -1
            elif not (EFF_LO <= br <= 0.95):
                flag = "  <- winner outside expected band"; ok = False
            elif sr >= EFF_LO and (m, n, k) != (2048, 4096, 4096):
                flag += "  <- stock inside winner band (record says bad)"; ok = False
            print(f"M{m:<5} N{n:<5} K{k:<5} {p['roof_tf']:6.1f}  {stock:6.1f}   {sr:.2f}      {best:6.1f}   {br:.2f}{flag}")
        print("CALIBRATION:", "model brackets the record" if ok else "see flags above")
        return 0 if ok else 1
    if not a.shape:
        ap.error("--shape M,N,K or --calibrate required")
    try:
        m, n, k = (int(x) for x in a.shape.split(","))
    except Exception:
        print(f"bad shape: {a.shape!r}", file=sys.stderr); return 1
    p = predict(m, n, k, a.dtype)
    print(f"SHAPE M={m} N={n} K={k}  dtype={a.dtype}  (gfx1201)")
    print(f"  roofline: {p['roof_tf']:.1f} TF  ({p['bound']}-bound, min traffic {p['traffic_mb']:.1f} MB)")
    print(f"  a good pick should bring: {p['band'][0]:.1f} - {p['band'][1]:.1f} TF")
    if a.measured is not None:
        print(f"  measured {a.measured} TF -> {classify(a.measured, p['roof_tf'], p['small'])}")
    else:
        print("  no measurement given - pass --measured TF to classify a pick, or let the scanner measure it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
