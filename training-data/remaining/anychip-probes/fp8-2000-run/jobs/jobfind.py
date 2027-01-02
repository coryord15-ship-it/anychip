import os, glob
base = os.path.expanduser('~/joe-link/jobs')
ds = sorted(glob.glob(base + '/20270101-04*'))
for d in ds: print(os.path.basename(d), flush=True)
for d in ds:
    if 'emul' in d:
        p = os.path.join(d, 'output.txt')
        if os.path.exists(p):
            txt = open(p).read()
            print('=== ', os.path.basename(d), 'len', len(txt), flush=True)
            print(txt[-2500:], flush=True)
print('DONE', flush=True)
