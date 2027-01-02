import json, os
p = os.path.expanduser('~/fp8-2000-run-out/why2_nan.json')
d = json.load(open(p))
print('RAWBUILTIN', d['raw_builtin_cvt_pk_compiles'], '|', d['raw_builtin_probe_out'][:120])
print('== W13 ==')
for r in d['w13']:
    print(r['fmt'], r['pattern'], r['bits'], 'hip', r['hip'], 'torch', r['torch'], 'triton', r['triton'])
print('== W14 clean_max ==', d['w14']['clean_max'])
for lane, tab in d['w14']['lanes'].items():
    print('--', lane)
    for vn, v in tab.items():
        print('  ', vn, v)
print('== triton codegen ==')
print(json.dumps(d['w14']['triton_codegen'], indent=1)[:1500])
print('DONE')
