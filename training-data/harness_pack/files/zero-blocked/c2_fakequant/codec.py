#!/usr/bin/env python3
"""NumPy FP8 codec for the C2 fake-quant harness (zero-blocked build).

Semantics are the house semantics, matched to harness/fp8ref.py:
  E4M3FN : bias 7, no Inf, NaN only at S.1111.111, max finite 448 (OCP, gfx1201)
  E5M2   : bias 15, IEEE-style specials, max finite 57344
Rounding is round-to-nearest-even over finite magnitudes. Overflow policy is
the pinned house policy (clamp-before-cast, per the FP8 lane-schism fix):
FN saturates to max finite; IEEE rounds to Inf only above the top midpoint.

NaN policy (W36 lesson, binding): NaN inputs are NEVER silently erased.
encode() maps NaN to the format's canonical NaN code and reports the count;
callers that need flagging get the mask from encode_with_mask().
"""
import numpy as np

class FP8Codec:
    def __init__(self, name, ebits, mbits, bias, specials):
        assert specials in ('ieee', 'fn')
        self.name, self.ebits, self.mbits, self.bias, self.specials = name, ebits, mbits, bias, specials
        self.emax_field = (1 << ebits) - 1
        self.max_code_mag = (1 << mbits) - 1
        self._build_luts()

    def _decode_one(self, code):
        sign = -1.0 if (code >> 7) & 1 else 1.0
        e = (code >> self.mbits) & self.emax_field
        m = code & self.max_code_mag
        if e == self.emax_field:
            if self.specials == 'ieee':
                return np.inf if m == 0 else np.nan
            if m == self.max_code_mag:
                return np.nan
            return sign * (1.0 + m / (1 << self.mbits)) * 2.0 ** (e - self.bias)
        if e == 0:
            return sign * (m / (1 << self.mbits)) * 2.0 ** (1 - self.bias)
        return sign * (1.0 + m / (1 << self.mbits)) * 2.0 ** (e - self.bias)

    def _build_luts(self):
        self.lut = np.array([self._decode_one(c) for c in range(256)], dtype=np.float64)
        # positive finite magnitudes, ascending, with their codes
        mags = [(c, self.lut[c]) for c in range(128) if np.isfinite(self.lut[c])]
        self.mag_codes = np.array([c for c, _ in mags], dtype=np.uint8)
        self.mag_vals = np.array([v for _, v in mags], dtype=np.float64)
        self.max_finite = float(self.mag_vals[-1])
        self.nan_code = 0x7F if self.specials == 'fn' else 0x7D  # canonical quiet NaN pattern

    def decode(self, codes):
        return self.lut[np.asarray(codes, dtype=np.uint8)]

    def encode(self, x):
        codes, _ = self.encode_with_mask(x)
        return codes

    def encode_with_mask(self, x):
        """x: float array -> (uint8 codes, nan_mask). RNE, clamp-before-cast."""
        x = np.asarray(x, dtype=np.float64)
        nan_mask = np.isnan(x)
        sign = (x < 0) | (np.signbit(x) & (x == 0))
        ax = np.abs(x)
        vals = self.mag_vals
        # bracket: index of first magnitude >= ax
        idx = np.searchsorted(vals, ax, side='left')
        idx_c = np.clip(idx, 1, len(vals) - 1)
        lo_v, hi_v = vals[idx_c - 1], vals[idx_c]
        exact = (idx < len(vals)) & (vals[np.clip(idx, 0, len(vals) - 1)] == ax)
        d_lo, d_hi = ax - lo_v, hi_v - ax
        pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((self.mag_codes[idx_c] & 1) == 1))
        # above max finite: idx == len(vals) -> saturate (fn) or midpoint rule (ieee)
        above = idx >= len(vals)
        if self.specials == 'ieee' and np.any(above):
            top, prev = vals[-1], vals[-2]
            mid = top + (top - prev) / 2.0
            # strictly above the top midpoint -> Inf; at the tie, fp8ref returns the
            # top code ('overflow-tie' falls through to the finite code). The lanes
            # diverge at exactly this point (FMT#35/#37: torch Inf, Triton saturate);
            # the codec mirrors the campaign reference, fp8ref.
            to_inf = above & (ax > mid)
            code_mag = np.where(to_inf, self.emax_field << self.mbits, self.mag_codes[-1])
            base = np.where(pick_hi & ~exact, self.mag_codes[idx_c], self.mag_codes[idx_c - 1])
            base = np.where(exact, self.mag_codes[np.clip(idx, 0, len(vals) - 1)], base)
            mag = np.where(above, code_mag, base)
        else:
            mag = np.where(pick_hi & ~exact, self.mag_codes[idx_c], self.mag_codes[idx_c - 1])
            mag = np.where(exact, self.mag_codes[np.clip(idx, 0, len(vals) - 1)], mag)
            mag = np.where(above, self.mag_codes[-1], mag)
        # infinities in input
        inf_in = np.isinf(x)
        if self.specials == 'ieee':
            mag = np.where(inf_in, self.emax_field << self.mbits, mag)
        else:
            mag = np.where(inf_in, self.mag_codes[-1], mag)  # FN has no Inf: saturate
        codes = (mag.astype(np.uint8) | np.where(sign, 0x80, 0).astype(np.uint8))
        codes = np.where(nan_mask, np.uint8(self.nan_code | (np.where(sign, 0x80, 0))), codes)
        return codes.astype(np.uint8), nan_mask


E4M3FN = FP8Codec('E4M3FN', 4, 3, 7, 'fn')
E5M2 = FP8Codec('E5M2', 5, 2, 15, 'ieee')
CODECS = {'e4m3fn': E4M3FN, 'e5m2': E5M2}


def fake_quant_array(x, codec, granularity='per-tensor', block=32, scale_round='rne'):
    """Quantize->dequantize a float array. Returns (dequantized float64, info).
    granularity: 'per-tensor' | 'per-row' (last axis is the row) | 'block' (flat blocks of `block`).
    scale_round: 'rne' | 'up' (ceil scale, the #161-163 overflow-safe direction) | 'down'."""
    x = np.asarray(x, dtype=np.float64)
    orig_shape = x.shape
    if granularity == 'per-tensor':
        groups = [x.reshape(-1)]
        def ungroup(gs): return gs[0].reshape(orig_shape)
    elif granularity == 'per-row':
        groups = [r.reshape(-1) for r in x.reshape(-1, x.shape[-1])] if x.ndim > 1 else [x.reshape(-1)]
        def ungroup(gs): return np.stack([g.reshape(x.shape[-1]) for g in gs]).reshape(orig_shape)
    elif granularity == 'block':
        flat = x.reshape(-1)
        pad = (-len(flat)) % block
        flatp = np.pad(flat, (0, pad))
        groups = [flatp[i:i + block] for i in range(0, len(flatp), block)]
        def ungroup(gs): return np.concatenate(gs)[:len(flat)].reshape(orig_shape)
    else:
        raise ValueError(granularity)
    out_groups, nan_total, scales = [], 0, []
    for g in groups:
        amax = np.max(np.abs(g)) if g.size else 0.0
        s = amax / codec.max_finite if amax > 0 else 1.0
        if scale_round == 'up':
            s = np.nextafter(s, np.inf) if s > 0 else s
        elif scale_round == 'down':
            s = np.nextafter(s, 0.0) if s > 0 else s
        codes, nmask = codec.encode_with_mask(g / s if s != 0 else g)
        nan_total += int(nmask.sum())
        out_groups.append(codec.decode(codes) * s)
        scales.append(s)
    info = {'nan_inputs': nan_total, 'scales': scales, 'granularity': granularity}
    return ungroup(out_groups), info
