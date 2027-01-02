import subprocess, json
B = '~/fp8-hammer/fp8bench'
for args in (['pick', 'e4m3', 'TN', '512', '512', '512'],
             ['pick', 'e4m3', 'NN', '512', '512', '512'],
             ['degen', 'e4m3', 'TN', 'aliasA'],
             ['batch', 'e4m3', 'TN', '256', '256', '256', '4', 'bcast']):
    r = subprocess.run([B] + args, capture_output=True, text=True, timeout=600)
    print('ARGS', args, 'rc', r.returncode)
    print(r.stdout[-1500:])
    print('STDERR', r.stderr[-300:])
    print('----')
