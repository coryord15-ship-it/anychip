import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import struct
def keys(path):
    out = []
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            f.seek(4 * nr, 1)
            out.append((name, nr))
    return out
for fn in ('act2_qwen4.bin', 'act2_qwen4_code.bin'):
    K = keys(os.path.expanduser(f'~/fp8-2000-run-out/{fn}'))
    moe = [k for k in K if 'moe' in k[0] or 'logit' in k[0] or 'router' in k[0]]
    print(fn, 'moe-ish entries:', len(moe), flush=True)
    for name, nr in moe[:6]: print('  ', name, nr, flush=True)
import os.path
print('l24 logits save:', os.path.exists(os.path.expanduser('~/fp8-2000-run-out/actq_l24_full_ffn_moe_logits-24.f32')),
      os.path.getsize(os.path.expanduser('~/fp8-2000-run-out/actq_l24_full_ffn_moe_logits-24.f32')) if os.path.exists(os.path.expanduser('~/fp8-2000-run-out/actq_l24_full_ffn_moe_logits-24.f32')) else 0, flush=True)
