#!/usr/bin/env python3
import os
for root, dirs, files in os.walk('/opt/rocm/include'):
    for f in files:
        if 'hipblas' in f.lower() or 'rocblas' in f.lower():
            print(os.path.join(root, f), flush=True)
    dirs[:] = [d for d in dirs if 'blas' in d.lower() or root == '/opt/rocm/include']
print('--- bin ---', flush=True)
for f in sorted(os.listdir('/opt/rocm/bin')):
    if 'blas' in f.lower() or 'hip' in f.lower():
        print(f, flush=True)
print('--- lib ---', flush=True)
for f in sorted(os.listdir('/opt/rocm/lib')):
    if 'blas' in f.lower():
        print(f, flush=True)
print('RECON22 DONE', flush=True)
