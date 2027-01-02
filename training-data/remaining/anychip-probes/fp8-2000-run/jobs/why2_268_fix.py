import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""#268 fix: scaled arms rerun with CALIBRATED per-tensor scales
(scale = amax/448) so no input saturates to torch's NaN code.
Merges into why2_268.json, preserving the poisoned-arm record."""
import subprocess, time, json
import numpy as np
import torch
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
W = os.path.expanduser('~/why-phase/n268')
assert '9070' in torch.cuda.get_device_name(0)

def run_shape(M, N, K, tag):
    g = torch.Generator(device='cuda').manual_seed(42 + M + K)
    a_f = torch.randn(M, K, device='cuda', generator=g) * 3.0
    bt_f = torch.randn(N, K, device='cuda', generator=g) * 2.0
    sa = float(a_f.abs().max().item()) / 448.0
    sb = float(bt_f.abs().max().item()) / 448.0
    A = (a_f / sa).to(torch.float8_e4m3fn)
    B = (bt_f / sb).to(torch.float8_e4m3fn).t()
    nan_codes = int((A.view(torch.uint8) == 0x7F).sum().item() + (A.view(torch.uint8) == 0xFF).sum().item()
                    + (B.t().contiguous().view(torch.uint8) == 0x7F).sum().item())
    with open(f'{W}/A.bin', 'wb') as fh: fh.write(A.view(torch.uint8).cpu().numpy().tobytes())
    with open(f'{W}/B.bin', 'wb') as fh: fh.write(B.t().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    sa_t = torch.tensor([sa], device='cuda'); sb_t = torch.tensor([sb], device='cuda')
    A_dq = A.float().double().cpu().numpy() * sa
    B_dq = B.float().double().cpu().numpy() * sb
    ref = A_dq @ B_dq
    entry = {'M': M, 'N': N, 'K': K, 'sa': sa, 'sb': sb, 'nan_codes_in_inputs': nan_codes}
    for otype, odt in ((0, torch.float32), (1, torch.bfloat16)):
        outp = f'{W}/hip_out_{tag}_{otype}.bin'
        rr = subprocess.run(f'{W}/n268 {W} {M} {N} {K} {sa} {sb} {otype} {outp}',
                            shell=True, capture_output=True, text=True)
        pick = [ln for ln in rr.stdout.splitlines() if 'pick' in ln or 'FAIL' in ln]
        t_out = torch._scaled_mm(A, B, scale_a=sa_t, scale_b=sb_t, out_dtype=odt)
        if otype == 0:
            hip = np.frombuffer(open(outp, 'rb').read(), dtype=np.float32).reshape(N, M).T.copy()
            tor = t_out.float().cpu().numpy()
            hb_b = hip.view(np.int32); tb_b = tor.view(np.int32); hip_f = hip
        else:
            hb_b = np.frombuffer(open(outp, 'rb').read(), dtype=np.uint16).reshape(N, M).T.copy()
            tb_b = t_out.view(torch.int16).cpu().numpy().astype(np.uint16)
            hip_f = (hb_b.astype(np.uint32) << 16).view(np.float32)
            tor = t_out.float().cpu().numpy()
        diff = hb_b != tb_b
        entry[f'otype{otype}'] = dict(
            pick=pick, ndiff=int(diff.sum()), total=int(diff.size),
            pct_diff=float(100.0 * diff.mean()),
            max_abs_delta=float(np.abs(hip_f - tor).max()),
            hip_rel_l2=float(np.linalg.norm(hip_f - ref) / np.linalg.norm(ref)),
            torch_rel_l2=float(np.linalg.norm(tor - ref) / np.linalg.norm(ref)))
        hb(f'{tag} otype={otype}: {entry[f"otype{otype}"]}')
    return entry

fixed = [run_shape(128, 128, 4096, 's1'), run_shape(256, 256, 2048, 's2'), run_shape(1024, 1024, 1024, 's3')]
d = json.load(open(f'{OUT}/why2_268.json'))
d['shapes_poisoned_arms_note'] = ('The original sa=0.0137/sb=0.0211 arms divided N(0,3) data by the small '
                                  'scales BEFORE the cast, so ~4% of inputs saturated to torch\'s e4m3 NaN '
                                  'code (0x7F) and every output was NaN. Notable accident: even so, hipBLASLt '
                                  'and _scaled_mm agreed BITWISE on all outputs (ndiff=0, all shapes, both '
                                  'output types) - the accumulated-NaN bit pattern is lane-independent here. '
                                  'The calibrated rerun below is the #268 measurement.')
d['shapes_scaled_calibrated'] = fixed
json.dump(d, open(f'{OUT}/why2_268.json', 'w'), indent=1)
hb('merged')
print('DONE')
