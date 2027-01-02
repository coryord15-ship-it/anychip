import os
p = os.path.expanduser('~/why-phase/w19/build.log')
txt = open(p).read() if os.path.exists(p) else 'no log'
import re
errs = [l for l in txt.splitlines() if 'error' in l.lower()]
print('\n'.join(errs[:12]) if errs else txt[:1500])
print('DONE')
