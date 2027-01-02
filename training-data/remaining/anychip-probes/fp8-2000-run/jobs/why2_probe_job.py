import os, glob
d = os.path.expanduser('~/joe-link/jobs/20270101-114126-why2-cap-analyse2')
print('exists', os.path.exists(d))
for f in sorted(glob.glob(d + '/*')):
    print(f, os.path.getsize(f))
    if f.endswith(('.log', '.txt', '.out', '.json')) and os.path.getsize(f) < 200000:
        print(open(f, errors='replace').read()[-2500:])
print('DONE')
