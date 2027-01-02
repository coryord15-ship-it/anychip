#!/usr/bin/env python3
"""Validate fmtquant.py against the repo's format_simulator:
(1) quantize_one agreement on every sim value x every format;
(2) encoder round-trip decode(encode(quantize_one(x))) == quantize_one(x)
    for every finite quantized value;
(3) reproduce the sim report's headline numbers (rel_rms per format)."""
import math
import os
import sys

sys.path.insert(0, os.path.expanduser("~/workspace/repo-fix/anychip"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import format_simulator as fs
import fmtquant as fq

sets = fq.sim_value_sets()
all_values = sets["house+unit"] + sets["weight_small"] + sets["wide"]
print("total values:", len(all_values))

ok = True
for name in fq.FORMAT_ORDER:
    cand_repo = fs.candidate_from_registry(name)
    cand_mine = fq.FORMATS[name]
    # semantics dicts must agree
    rp, mp = fs._params(cand_repo), fq._params(cand_mine)
    for k in ("exponent", "mantissa", "bias", "overflow", "top_field", "subnormals"):
        if rp[k] != mp[k]:
            print(f"PARAM MISMATCH {name} {k}: repo={rp[k]} mine={mp[k]}")
            ok = False
    encode, table = fq.build_encoder(cand_mine)
    n_inf = 0
    for x in all_values:
        a = fs.quantize_one(x, cand_repo)
        b = fq.quantize_one(x, cand_mine)
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            print(f"QUANT MISMATCH {name} x={x!r}: repo={a!r} mine={b!r}")
            ok = False
            break
        if math.isinf(b):
            n_inf += 1
            continue
        code = encode(b)
        back = table[code]
        if back != b:
            print(f"ROUNDTRIP MISMATCH {name} x={x!r} q={b!r} code={code} back={back!r}")
            ok = False
            break
    # reproduce sim metrics over the full set
    sim = fs.simulate(all_values, cand_repo)
    print(f"{name}: repo rel_rms={sim['rel_rms_error']:.6f} rms={sim['rms_error']:.6f} "
          f"overflow={sim['overflow_count']} (mine inf count={n_inf})")
print("ALL OK" if ok else "FAILURES FOUND")
sys.exit(0 if ok else 1)
