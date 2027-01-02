#!/usr/bin/env python3
"""Queue #15 - grade the ungraded game data classes (geometry, skinning,
animation curves, SDF) with the same error-vs-bits treatment #7 gave
textures. ALL data is SYNTHETIC, generated here with numpy (seeded).
Pure numpy, VM-only. Output: results JSON + printed tables.

Encodings (honest, round-to-nearest, decode = what a loader would get):
  fp32, fp16, bf16          - numpy native casts
  fp8_e4m3                  - exact codebook nearest-neighbour, per-block
                              scale (block = whole array unless stated)
  int8/int16 normalized     - uniform grid over the array's [min,max]
                              (per-axis / per-channel where stated)
  class-specific            - octahedral normals, renormalized skinning
                              weights, keyframe+lerp animation
"""
import json
import numpy as np

rng = np.random.default_rng(20261231)
OUT = {}

# ---------------------------------------------------------------- helpers
def q_fp16(x):  return x.astype(np.float16).astype(np.float64)
def q_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)
    return u.view(np.float32).astype(np.float64)

def _e4m3_book():
    vals = [0.0]
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN code
            if e == 0:
                v = (m / 8.0) * 2.0**-6
            else:
                v = (1.0 + m / 8.0) * 2.0**(e - 7)
            if v > 0:
                vals.append(v)
    pos = np.array(sorted(set(vals)))
    return pos

_E4M3 = _e4m3_book()
_E4M3_MID = (_E4M3[:-1] + _E4M3[1:]) / 2.0

def q_fp8_e4m3(x, scale=None):
    """Per-array symmetric scale so max|x| maps to 448, then exact e4m3 NN."""
    x = np.asarray(x, dtype=np.float64)
    if scale is None:
        mx = np.max(np.abs(x))
        scale = mx / 448.0 if mx > 0 else 1.0
    xs = x / scale
    idx = np.searchsorted(_E4M3_MID, np.abs(xs))
    mag = _E4M3[idx]
    return np.sign(xs) * mag * scale

def q_uniform(x, bits, lo=None, hi=None):
    """Uniform integer grid over [lo,hi] (default: array min/max)."""
    x = np.asarray(x, dtype=np.float64)
    if lo is None: lo = x.min()
    if hi is None: hi = x.max()
    levels = 2**bits - 1
    if hi == lo: return x.copy()
    q = np.round((x - lo) / (hi - lo) * levels)
    return lo + q / levels * (hi - lo)

def rel_rms(err, ref):
    return float(np.sqrt(np.mean(err**2)) / (np.sqrt(np.mean(ref**2)) + 1e-300))

# ================================================================ GEOMETRY
# Parametric torus (R=3, r=1) + displaced sphere, sampled grids.
nu, nv = 256, 128
u = np.linspace(0, 2*np.pi, nu, endpoint=False)
v = np.linspace(0, 2*np.pi, nv, endpoint=False)
U, V = np.meshgrid(u, v, indexing='ij')
torus = np.stack([(3+np.cos(V))*np.cos(U), (3+np.cos(V))*np.sin(U), np.sin(V)], -1)
# analytic torus normals
n_torus = np.stack([np.cos(V)*np.cos(U), np.cos(V)*np.sin(U), np.sin(V)], -1)
# displaced sphere: radius modulated by low-freq sinusoids (organic blob)
th = np.linspace(0, np.pi, nv); ph = np.linspace(0, 2*np.pi, nu, endpoint=False)
TH, PH = np.meshgrid(th, ph, indexing='ij')
rad = 2.0 + 0.25*np.sin(3*TH)*np.cos(2*PH) + 0.12*np.sin(5*PH+1.3)
sphere = np.stack([rad*np.sin(TH)*np.cos(PH), rad*np.sin(TH)*np.sin(PH), rad*np.cos(TH)], -1)
pos = np.concatenate([torus.reshape(-1,3), sphere.reshape(-1,3)])
# sphere normals approx via radial direction (fine for grading purposes)
n_sph = sphere.reshape(-1,3) / np.linalg.norm(sphere.reshape(-1,3), axis=1, keepdims=True)
nrm = np.concatenate([n_torus.reshape(-1,3), n_sph])
diag = float(np.linalg.norm(pos.max(0)-pos.min(0)))

geo = {}
enc_pos = {
    'fp32':            (96, pos.astype(np.float32).astype(np.float64)),
    'fp16':            (48, q_fp16(pos)),
    'bf16':            (48, q_bf16(pos)),
    'fp8_e4m3 (array scale)': (24, q_fp8_e4m3(pos)),
    'int16 norm/axis': (48, np.stack([q_uniform(pos[:,i],16) for i in range(3)],-1)),
    'int8 norm/axis':  (24, np.stack([q_uniform(pos[:,i],8) for i in range(3)],-1)),
}
for name,(bits,dec) in enc_pos.items():
    e = dec - pos
    geo[name] = dict(bits_per_vertex=bits,
                     rms=float(np.sqrt(np.mean(e**2))),
                     max=float(np.max(np.abs(e))),
                     rms_pct_diag=100*float(np.sqrt(np.mean(e**2)))/diag)
OUT['geometry_positions'] = geo

# ---------------------------------------------------------------- normals
def ang_err(a, b):
    a = a/np.linalg.norm(a,axis=1,keepdims=True); b = b/np.linalg.norm(b,axis=1,keepdims=True)
    c = np.clip(np.sum(a*b,axis=1), -1, 1)
    return np.degrees(np.arccos(c))

def oct_encode(n):
    p = n[:,:2] / (np.abs(n).sum(axis=1, keepdims=True) + 1e-300)
    below = n[:,2] < 0
    px, py = p[:,0].copy(), p[:,1].copy()
    p[below,0] = (1-np.abs(py[below])) * np.where(px[below]>=0,1,-1)
    p[below,1] = (1-np.abs(px[below])) * np.where(py[below]>=0,1,-1)
    return p

def oct_decode(p):
    x, y = p[:,0], p[:,1]
    z = 1 - np.abs(x) - np.abs(y)
    below = z < 0
    ox, oy = x.copy(), y.copy()
    x[below] = (1-np.abs(oy[below])) * np.where(ox[below]>=0,1,-1)
    y[below] = (1-np.abs(ox[below])) * np.where(oy[below]>=0,1,-1)
    n = np.stack([x,y,z],-1)
    return n/np.linalg.norm(n,axis=1,keepdims=True)

nrm_enc = {
    'fp32':            (96, nrm.astype(np.float32).astype(np.float64)),
    'fp16':            (48, q_fp16(nrm)),
    'bf16':            (48, q_bf16(nrm)),
    'fp8_e4m3 (array scale)': (24, q_fp8_e4m3(nrm)),
    'int8 snorm/comp': (24, q_uniform(nrm, 8, -1.0, 1.0)),
    'octahedral int8': (16, oct_decode(q_uniform(oct_encode(nrm), 8, -1.0, 1.0))),
    'octahedral int16':(32, oct_decode(q_uniform(oct_encode(nrm),16, -1.0, 1.0))),
}
nrm_out = {}
for name,(bits,dec) in nrm_enc.items():
    ae = ang_err(nrm, dec)
    nrm_out[name] = dict(bits_per_vertex=bits, mean_deg=float(ae.mean()),
                         p99_deg=float(np.percentile(ae,99)), max_deg=float(ae.max()))
OUT['normals'] = nrm_out

# ================================================================ SKINNING
# 20k vertices x 4 influences; weights = normalized Exp(1) draws thinned
# by a sparsity draw (Dirichlet alpha~0.7 character: one dominant weight).
NV = 20000
w = rng.gamma(0.7, 1.0, size=(NV,4))
w = w / w.sum(axis=1, keepdims=True)
w = np.sort(w, axis=1)[:, ::-1]  # descending, like authored weights
IDX_BITS = 4*8  # 4 joint indices, uint8 each - constant across encodings

def renorm(x):
    s = x.sum(axis=1, keepdims=True)
    return x / np.where(s==0, 1, s)

skin_enc = {
    'fp32':            (4*32, w.astype(np.float32).astype(np.float64)),
    'fp16':            (4*16, q_fp16(w)),
    'bf16':            (4*16, q_bf16(w)),
    'fp8_e4m3 (array scale)': (4*8, q_fp8_e4m3(w)),
    'int8 norm, raw':  (4*8, q_uniform(w, 8, 0.0, 1.0)),
    'int8 norm + renorm': (4*8, renorm(q_uniform(w, 8, 0.0, 1.0))),
    'uint8 grid + renorm (1/255 steps)': (4*8, renorm(np.round(w*255)/255.0)),
}
skin_out = {}
for name,(wbits,dec) in skin_enc.items():
    e = dec - w
    skin_out[name] = dict(bits_weights=wbits, bits_total=wbits+IDX_BITS,
                          l1_per_row=float(np.abs(e).sum(axis=1).mean()),
                          max_comp=float(np.max(np.abs(e))),
                          rowsum_err_max=float(np.max(np.abs(dec.sum(axis=1)-1.0))))
OUT['skinning_weights'] = skin_out

# ================================================================ ANIMATION
# 600 frames @60fps. Channels: translation (smooth damped-sinusoid mix,
# range ~4), rotation angle (smooth oscillation, range ~1.2 rad),
# scale (narrow band around 1.0: 0.8-1.2).
t = np.arange(600)/60.0
def damped_sin(freqs, amps, decays, phases):
    y = np.zeros_like(t)
    for f,a,d,p in zip(freqs,amps,decays,phases):
        y += a*np.exp(-d*t)*np.sin(2*np.pi*f*t+p)
    return y
chan = {
    'translation': damped_sin([0.4,1.1,2.7],[1.6,0.7,0.25],[0.05,0.12,0.3],[0.0,1.1,2.4]),
    'rotation':    damped_sin([0.3,0.9],[0.55,0.2],[0.03,0.1],[0.5,2.0]),
    'scale':       1.0 + damped_sin([0.5,1.7],[0.13,0.05],[0.06,0.15],[1.0,0.3]),
}
def keyframe_lerp(y, K, bits):
    keys = np.arange(0, len(y), K)
    if keys[-1] != len(y)-1: keys = np.append(keys, len(y)-1)
    qk = q_uniform(y[keys], bits)
    return np.interp(np.arange(len(y)), keys, qk), len(keys)

anim_out = {}
for cname, y in chan.items():
    rng_span = float(y.max()-y.min())
    rows = {}
    cands = {
        'fp32': (32, y.astype(np.float32).astype(np.float64)),
        'fp16': (16, q_fp16(y)),
        'bf16': (16, q_bf16(y)),
        'fp8_e4m3 (channel scale)': (8, q_fp8_e4m3(y)),
        'int16 norm/channel': (16, q_uniform(y,16)),
        'int8 norm/channel': (8, q_uniform(y,8)),
    }
    for name,(bits,dec) in cands.items():
        e = dec-y
        rows[name] = dict(bits_per_sample=bits, rms=float(np.sqrt(np.mean(e**2))),
                          max=float(np.max(np.abs(e))), rms_pct_range=100*float(np.sqrt(np.mean(e**2)))/rng_span)
    for K in (4, 8):
        dec, nk = keyframe_lerp(y, K, 16)
        e = dec-y
        rows[f'keyframe int16 every {K}f + lerp'] = dict(
            bits_per_sample=round(16/K,2), rms=float(np.sqrt(np.mean(e**2))),
            max=float(np.max(np.abs(e))), rms_pct_range=100*float(np.sqrt(np.mean(e**2)))/rng_span,
            n_keys=int(nk))
    anim_out[cname] = dict(range=rng_span, rows=rows)
OUT['animation'] = anim_out

# ================================================================ SDF
# 64^3 grid over [-2,2]^3. Analytic SDF: min(sphere r=1.2, torus R=1.1 r=0.45)
# with a smooth-min blend - a CSG-ish field with a genuine surface band.
N = 64
ax = np.linspace(-2, 2, N)
gx, gy, gz = np.meshgrid(ax, ax, ax, indexing='ij')
p = np.stack([gx, gy, gz], -1)
d_sph = np.linalg.norm(p, axis=-1) - 1.2
q2 = np.stack([np.linalg.norm(p[...,:2], axis=-1) - 1.1, p[...,2]], -1)
d_tor = np.linalg.norm(q2, axis=-1) - 0.45
k = 0.25
h = np.clip(0.5 + 0.5*(d_tor - d_sph)/k, 0, 1)
sdf = (d_tor*(1-h) + d_sph*h - k*h*(1-h)).astype(np.float64)
band = np.abs(sdf) < 0.1  # near-surface band: what raymarching/collision reads

sdf_enc = {
    'fp32': (32, sdf.astype(np.float32).astype(np.float64)),
    'fp16': (16, q_fp16(sdf)),
    'bf16': (16, q_bf16(sdf)),
    'fp8_e4m3 (volume scale)': (8, q_fp8_e4m3(sdf)),
    'int16 norm/volume': (16, q_uniform(sdf,16)),
    'int8 norm/volume': (8, q_uniform(sdf,8)),
}
sdf_out = {}
voxel = float(ax[1]-ax[0])
for name,(bits,dec) in sdf_enc.items():
    e = dec - sdf
    eb = e[band]
    sdf_out[name] = dict(bits_per_voxel=bits,
                         rms=float(np.sqrt(np.mean(e**2))),
                         max=float(np.max(np.abs(e))),
                         band_rms=float(np.sqrt(np.mean(eb**2))),
                         band_max=float(np.max(np.abs(eb))),
                         band_rms_in_voxels=float(np.sqrt(np.mean(eb**2)))/voxel)
OUT['sdf'] = dict(voxel_size=voxel, value_range=[float(sdf.min()), float(sdf.max())],
                  band_voxels=int(band.sum()), rows=sdf_out)

with open('results-wave4-15.json','w') as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1))
