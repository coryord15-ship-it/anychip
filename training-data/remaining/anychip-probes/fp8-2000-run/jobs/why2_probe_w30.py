import os
p = os.path.expanduser('~/joe-link/jobs/20270101-114657-why2-w30/output.txt')
if os.path.exists(p):
    txt = open(p, errors='replace').read()
    print('output.txt bytes:', len(txt))
    print(txt[-1200:])
else:
    print('no output.txt')
print('DONE')
