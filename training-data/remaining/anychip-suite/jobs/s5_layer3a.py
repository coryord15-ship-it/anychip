#!/usr/bin/env python3
"""Battery session 5 — Layer 3 (conversion lanes) part A:
torch-GPU / torch-CPU / Triton lanes vs the Layer 0 definition
(refs/genref.py OCP semantics + sessions 2-3 FNUZ rule; probes
and expected codes generated on the VM by refs/make_s5_probes.py).
Must-reproduce gate cells run first and are reported before the
matrix. Untimed (behaviour layer); device attribution recorded."""
import base64, json, os, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (PCI 0000:03:00.0, hwmon7) + host CPU",
                    "stack": "torch 2.11.0+rocm7.2, triton (torch-bundled)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

P = json.loads(r'''{"bits_b64": "TRAINING_PAYLOAD payloads/85b7d75bc9b2b198.b64.txt", "class_legend": ["boundary", "exact", "f16bf16", "midpoint", "rand_hot", "rand_logspread", "rand_unit", "rand_weight", "special_inf", "special_nan", "special_negzero", "special_zero", "subnormal"], "class_codes": "TRAINING_PAYLOAD payloads/57e39ea65a5f5b4e.b64.txt", "expected_b64": {"E4M3FN": "TRAINING_PAYLOAD payloads/5b52737bcb2359c7.b64.txt", "E5M2": "TRAINING_PAYLOAD payloads/519eb11ecd28fb22.b64.txt", "E4M3FNUZ": "TRAINING_PAYLOAD payloads/e8f5dc8aa9bd4f3d.b64.txt", "E5M2FNUZ": "TRAINING_PAYLOAD payloads/6940ce31cbdba8d7.b64.txt"}, "n": 4956}''')
bits = np.frombuffer(base64.b64decode(P['bits_b64']), dtype='<u4')
classes = [P['class_legend'][ord(ch) - 65] for ch in P['class_codes']]
EXP = {nm: np.frombuffer(base64.b64decode(b), dtype=np.uint8)
       for nm, b in P['expected_b64'].items()}
x32 = bits.view(np.float32).copy()
N = len(bits)
res['n_probes'] = N
idx_by_val = {}
for i, v in enumerate(x32):
    idx_by_val.setdefault(float(v), []).append(i)
def find(v):
    return idx_by_val[float(np.float32(v))][0]

import torch
assert torch.cuda.is_available()
dev = torch.device('cuda:0')
res['torch_device'] = torch.cuda.get_device_name(0)

# ---------- GATE: must-reproduce cells (sessions 2-3) ----------
beat("gate cells")
gate = {}
def gate_check(name, cond, detail):
    gate[name] = {'pass': bool(cond), 'detail': detail}
    beat(f"GATE {name}: {'PASS' if cond else 'FAIL'} — {detail}")
tg = torch.tensor(x32, device=dev)
c_fn = tg.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().astype(np.uint8)
c_uz = tg.to(torch.float8_e4m3fnuz).view(torch.uint8).cpu().numpy().astype(np.uint8)
gate_check('E4M3FN_448_clamps_0x7E', c_fn[find(448.0)] == 0x7E, f"got {c_fn[find(448.0)]:#04x}")
gate_check('E4M3FN_464_top_midpoint_clamps_0x7E', c_fn[find(464.0)] == 0x7E, f"got {c_fn[find(464.0)]:#04x}")
i_above = find(np.float32(464.0 * 1.01))
gate_check('E4M3FN_above_464_NaN_out_0x7F', c_fn[i_above] == 0x7F, f"got {c_fn[i_above]:#04x} at {float(x32[i_above])}")
i247 = find(np.float32(248.0 * 0.999999))
gate_check('E4M3FNUZ_just_below_248_clamps_finite_0x7F', c_uz[i247] == 0x7F, f"got {c_uz[i247]:#04x} at {float(x32[i247])}")
i244 = find(244.0)
gate_check('E4M3FNUZ_244_clamps_finite_0x7F', c_uz[i244] == 0x7F, f"got {c_uz[i244]:#04x}")
gate_check('E4M3FNUZ_248_midpoint_NaN_0x80', c_uz[find(248.0)] == 0x80, f"got {c_uz[find(248.0)]:#04x}")
rb = torch.tensor([0x80], dtype=torch.uint8, device=dev).view(torch.float8_e4m3fnuz).float().cpu().item()
gate_check('E4M3FNUZ_0x80_reads_back_NaN', rb != rb, f"readback {rb}")
res['gate'] = gate

# ---------- torch lanes ----------
DT = {'FP16': torch.float16, 'BF16': torch.bfloat16,
      'E4M3FN': torch.float8_e4m3fn, 'E5M2': torch.float8_e5m2,
      'E4M3FNUZ': torch.float8_e4m3fnuz, 'E5M2FNUZ': torch.float8_e5m2fnuz}
def torch_codes(t, dt, nm):
    c = t.to(dt)
    if nm == 'FP16':
        return (c.view(torch.int16).cpu().numpy().astype(np.uint32) & 0xFFFF).astype(np.uint16)
    if nm == 'BF16':
        return (c.view(torch.int16).cpu().numpy().astype(np.uint32) & 0xFFFF).astype(np.uint16)
    return c.view(torch.uint8).cpu().numpy().astype(np.uint8)

# definitions for FP16 (numpy IEEE cast) and BF16 (RNE trick)
def16 = x32.astype(np.float16).view(np.uint16).astype(np.uint32)
u = x32.view(np.uint32)
defbf16 = (((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16) & 0xFFFF).astype(np.uint32)
# numpy float16 cast of NaN may canonicalize payload; definition
# comparison for NaN-input rows is by class (see below).

NANPAT = {'E4M3FN': lambda c: c == 0x7F or c == 0xFF,
          'E5M2': lambda c: (c & 0x7F) > 0x7C,
          'E4M3FNUZ': lambda c: c == 0x80 or c == 0xFF,
          'E5M2FNUZ': lambda c: c == 0x80 or c == 0xFF,
          'FP16': lambda c: (c & 0x7C00) == 0x7C00 and (c & 0x03FF) != 0,
          'BF16': lambda c: (c & 0x7F80) == 0x7F80 and (c & 0x007F) != 0}
def compare(codes, nm):
    exp = EXP[nm] if nm in EXP else (def16 if nm == 'FP16' else defbf16)
    codes = codes.astype(np.uint32)
    exp = exp.astype(np.uint32)
    mism = codes != exp
    nanrow = np.array([cl == 'special_nan' for cl in classes])
    # NaN-input rows: class-compare (any NaN pattern counts as match)
    nanpat = NANPAT[nm]
    classmatch = np.array([bool(nanpat(int(c))) for c in codes])
    mism_eff = mism & ~(nanrow & classmatch)
    by_class = {}
    for cl in sorted(set(classes)):
        m = np.array([c == cl for c in classes])
        by_class[cl] = {'n': int(m.sum()), 'mismatch': int((mism_eff & m).sum()),
                        'mismatch_exact': int((mism & m).sum())}
    rows = []
    directed = ~np.array([cl.startswith('rand') for cl in classes])
    for i in np.where(mism_eff & directed)[0]:
        rows.append({'i': int(i), 'x': float(x32[i]), 'class': classes[i],
                     'lane': int(codes[i]), 'expected': int(exp[i])})
    return {'mismatch': int(mism_eff.sum()), 'mismatch_exact': int(mism.sum()),
            'by_class': by_class, 'directed_mismatches': rows[:60]}

lanes = {}
tc = torch.tensor(x32, device='cpu')
for nm, dt in DT.items():
    lanes[f'torch_cpu_{nm}'] = compare(torch_codes(tc, dt, nm), nm)
    beat(f"torch_cpu {nm}: mism {lanes[f'torch_cpu_{nm}']['mismatch']}")
for nm, dt in DT.items():
    lanes[f'torch_gpu_{nm}'] = compare(torch_codes(tg, dt, nm), nm)
    beat(f"torch_gpu {nm}: mism {lanes[f'torch_gpu_{nm}']['mismatch']}")
res['lanes'] = lanes

# FP64-source arm (directed subset): does the lane double-round?
beat("fp64-source arm")
dir_idx = np.array([i for i, cl in enumerate(classes) if not cl.startswith('rand')])
t64 = torch.tensor(x32[dir_idx].astype(np.float64), device=dev)
arm = {}
for nm in ('E4M3FN', 'E5M2', 'E4M3FNUZ', 'E5M2FNUZ'):
    c64 = torch_codes(t64, DT[nm], nm)
    c32 = torch_codes(tg, DT[nm], nm)[dir_idx]
    arm[nm] = {'differ_from_f32_source': int((c64 != c32).sum()),
               'n': int(len(dir_idx))}
    beat(f"fp64-source {nm}: {arm[nm]['differ_from_f32_source']} of {len(dir_idx)} differ from f32-source")
res['fp64_source_arm'] = arm

# ---------- Triton lane ----------
beat("triton lane")
try:
    import triton, triton.language as tl
    res['triton_version'] = triton.__version__
    @triton.jit
    def castk(x_ptr, o_ptr, n, BLOCK: tl.constexpr, DT: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m)
        y = x.to(DT)
        tl.store(o_ptr + offs, y.to(tl.int16, bitcast=True), mask=m)
    xt = torch.tensor(x32, device=dev)
    TR = {'E4M3FN': tl.float8e4nv, 'E5M2': tl.float8e5,
          'E4M3FNUZ': getattr(tl, 'float8e4b8', None),
          'E5M2FNUZ': getattr(tl, 'float8e5b16', None),
          'FP16': tl.float16, 'BF16': tl.bfloat16}
    for nm, dt in TR.items():
        key = f'triton_{nm}'
        if dt is None:
            lanes[key] = {'wall': 'dtype absent in this triton'}
            beat(f"triton {nm}: WALL dtype absent")
            continue
        try:
            out = torch.empty(N, dtype=torch.int16, device=dev)
            grid = ((N + 1023) // 1024,)
            castk[grid](xt, out, N, BLOCK=1024, DT=dt)
            torch.cuda.synchronize()
            raw = out.cpu().numpy()
            if nm.startswith(('E4', 'E5')):
                codes = (raw & 0xFF).astype(np.uint8)
            else:
                codes = (raw.astype(np.uint32) & 0xFFFF).astype(np.uint16)
            lanes[key] = compare(codes, nm)
            beat(f"triton {nm}: mism {lanes[key]['mismatch']}")
        except Exception as ex:
            lanes[key] = {'wall': f'{type(ex).__name__}: {str(ex)[:200]}'}
            beat(f"triton {nm}: WALL {str(ex)[:120]}")
except Exception as ex:
    res['triton_wall'] = f'{type(ex).__name__}: {str(ex)[:200]}'
    beat(f"triton import WALL {str(ex)[:120]}")
res['lanes'] = lanes

with open(os.path.join(OUT, 's5_layer3a.json'), 'w') as f:
    json.dump(res, f, indent=1)
for k, v in lanes.items():
    print(k, v.get('mismatch', v.get('wall')), flush=True)
beat("layer3a complete")
