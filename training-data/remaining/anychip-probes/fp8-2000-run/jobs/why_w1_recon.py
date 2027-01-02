#!/usr/bin/env python3
import os, glob
home = os.path.expanduser('~')
print('--- home dirs/files matching wave/err ---', flush=True)
for p in sorted(glob.glob(home + '/*')):
    print(p, flush=True)
for pat in ['~/wave3*', '~/*wave3*', '~/fp8-state/*', '~/*errk*', '~/*error*']:
    for p in sorted(glob.glob(os.path.expanduser(pat))):
        print('MATCH', pat, p, flush=True)
print('DONE', flush=True)
