import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_w17w15w18.json')))
for g in ('cache_s', 'kv'):
    print(g, 'worst by amax/rms:')
    for r in d['w18'][g]['worst']:
        print('  ', r['name'], 'amax/rms', round(r['amax_over_rms'], 1), 'kurt', round(r['kurtosis'], 1))
print('qwen4 breachers:', list(d['w17_qwen4']['top_breachers'].items())[:3])
print('DONE')
