import re, glob
for path in glob.glob('/opt/rocm/include/miopen/*.h'):
    h = open(path).read()
    for m in re.finditer(r'[Ff]loat8|FP8|fp8', h):
        s = max(0, m.start()-110); print(path.split('/')[-1], '::', h[s:m.start()+60].replace('\n',' '))
        print('---')
print('DONE')
