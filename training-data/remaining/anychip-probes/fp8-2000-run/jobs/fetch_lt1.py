import base64, gzip, os
TARGET = 'layout_torch1.json'
p = os.path.expanduser(f'~/fp8-2000-run-out/{TARGET}')
raw = open(p, 'rb').read()
b64 = base64.b64encode(gzip.compress(raw, 9)).decode()
print(f'FETCH {TARGET} raw={len(raw)} b64={len(b64)}', flush=True)
CH = 6000
n = (len(b64) + CH - 1) // CH
for i in range(n):
    print(f'CHUNK {i + 1}/{n} {b64[i * CH:(i + 1) * CH]}', flush=True)
print('FETCH_DONE', flush=True)
