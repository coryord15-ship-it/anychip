import os
p = os.path.expanduser('~/joe-link/jobs/20270101-041153-emul-gpu2/output.txt')
txt = open(p).read()
print(txt[:1600], flush=True)
print('DONE', flush=True)
