#!/usr/bin/env python3
"""Recon: list ~/fp8-2000-run-out files matching the layer-24 full saves."""
import glob, os

OUTD = os.path.expanduser('~/fp8-2000-run-out')
for p in sorted(glob.glob(f'{OUTD}/*')):
    n = os.path.basename(p)
    if '24' in n or 'full' in n or n.endswith('.f32'):
        print(f'{n} {os.path.getsize(p)}', flush=True)
print('RECON_DONE', flush=True)
