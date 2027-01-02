import os, glob
ds = sorted(glob.glob(os.path.expanduser('~/joe-link/jobs/20270101-04*-capture9')))
p = os.path.join(ds[-1], 'output.txt')
txt = open(p).read()
print(txt[:3000], flush=True)
print('DONE', flush=True)
