import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_nan.json')))
print('== W13 hip lane ==')
for r in d['w13']:
    print(r['fmt'], r['pattern'], r['bits'], 'hip', r['hip'], 'torch', r['torch'], 'triton', r['triton'])
pk = d['w13_pk_builtin']
names = ['+qNaN canon', '-qNaN canon', '+qNaN pay1', '-qNaN pay1', '+qNaN maxpay', '-qNaN maxpay',
         '+sNaN min', '-sNaN min', '+sNaN max', '-sNaN max', '+Inf', '-Inf', '+1.0', '-1.0',
         '+448', '-448', '+57344', '-57344']
print('== pk builtin rows: pattern -> fp8 word, bf8 word (byte0=src0 code) ==')
for (b, (w8, wb)), nm in zip(sorted(pk['rows'].items(), key=lambda kv: list(pk['rows']).index(kv[0])), names):
    pass
order = ['7fc00000', 'ffc00000', '7fc00001', 'ffc00001', '7fffffff', 'ffffffff', '7f800001', 'ff800001',
         '7fbfffff', 'ffbfffff', '7f800000', 'ff800000', '3f800000', 'bf800000', '43e00000', 'c3e00000',
         '47600000', 'c7600000']
for b, nm in zip(order, names):
    w8, wb = pk['rows'][b]
    print(nm, b, 'fp8byte0', w8[-2:], 'bf8byte0', wb[-2:], 'words', w8, wb)
print('DONE')
