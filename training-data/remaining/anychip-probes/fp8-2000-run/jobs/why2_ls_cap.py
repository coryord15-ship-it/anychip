import os
D = os.path.expanduser('~/fp8-2000-run-out')
for f in sorted(os.listdir(D)):
    if 'series' in f or 'stats' in f or f.endswith('.json'):
        print(f, os.path.getsize(f'{D}/{f}'))
print('DONE')
