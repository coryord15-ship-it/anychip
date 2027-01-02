#!/usr/bin/env python3
"""Generate the session-5 Layer 2 verification artifact: for each
posit/takum/log format, the sha256 of its float64 magnitude ladder
(positive codes ascending) + spot (code, value) pairs + endpoints.
The PC grading job builds its ladders from the same definitions
and must reproduce the hash exactly before grading (the ladders
are dyadic rationals, float64-exact; log ladders are float64 by
definition). Output: s5_luts.json beside this file."""
import hashlib, json, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from positref import POSITS, TAKUMS, LOGS

out = {}
for nm, f in list(POSITS.items()) + list(TAKUMS.items()):
    mags = f._mags  # [(Fraction value, positive code)] ascending
    vals = [float(v) for v, _ in mags]
    codes = [c for _, c in mags]
    h = hashlib.sha256(b''.join(struct.pack('<d', v) for v in vals)).hexdigest()
    spots = []
    for i in range(0, len(mags), max(1, len(mags) // 24)):
        spots.append([codes[i], vals[i]])
    spots.append([codes[-1], vals[-1]])
    out[nm] = {'sha256': h, 'n_mag': len(mags), 'spots': spots,
               'maxpos': vals[-1], 'minpos': vals[0],
               'full': vals if len(vals) <= 256 else None,
               'full_codes': codes if len(codes) <= 256 else None}
for nm, f in LOGS.items():
    vals = f.magnitudes()
    h = hashlib.sha256(b''.join(struct.pack('<d', v) for v in vals)).hexdigest()
    out[nm] = {'sha256': h, 'n_mag': len(vals),
               'spots': [[i + 1, vals[i]] for i in range(0, len(vals), max(1, len(vals) // 24))],
               'maxpos': vals[-1], 'minpos': vals[0],
               'full': vals, 'full_codes': list(range(1, len(vals) + 1))}
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), 's5_luts.json')
with open(dst, 'w') as fh:
    json.dump(out, fh)
print('wrote', dst, {k: v['n_mag'] for k, v in out.items()})
