// C1 — shared FP8 (E4M3FN) GLSL routines: packed-uint LUT emulation lane.
// No FP8 extension is assumed: codes travel as bytes packed in uints, values
// come from a 256-entry float LUT uploaded by the host. If a future driver
// exposes VK_KHR_shader_float8, this harness remains the reference lane the
// native lane is graded against (faithful-first, per the emulation rule).

// decode: LUT indexed by the raw byte
float fp8_decode(uint code, float lut[256]) { return lut[code & 0xFFu]; }

// encode one float to an E4M3FN code: RNE over finite magnitudes,
// clamp-before-cast (saturate to 448), NaN -> canonical 0x7F (sign kept).
// lut_pos holds the 128 positive-magnitude values in code order (0..127).
uint fp8_encode(float x, float lut_pos[128]) {
    if (isnan(x)) return ((floatBitsToUint(x) & 0x80000000u) != 0u) ? 0xFFu : 0x7Fu;
    uint sign = (floatBitsToUint(x) & 0x80000000u) != 0u ? 0x80u : 0u;
    float ax = abs(x);
    if (ax == 0.0) return sign;
    // bracket over finite positive codes 0..126 (127 is the NaN pattern;
    // 448 is code 126 = 0x7E, and lut_pos[127] is never read)
    uint lo = 0u, hi = 126u;
    if (ax >= lut_pos[126]) return sign | 126u;  // saturate
    while (hi - lo > 1u) { uint mid = (lo + hi) >> 1; if (lut_pos[mid] <= ax) lo = mid; else hi = mid; }
    float dlo = ax - lut_pos[lo], dhi = lut_pos[lo + 1u] - ax;
    uint pick = lo;
    if (dhi < dlo) pick = lo + 1u;
    else if (dhi == dlo && (lo & 1u) == 1u) pick = lo + 1u;  // tie -> even code
    return sign | pick;
}

uint unpack_code(uint packed, uint idx) { return (packed >> (8u * idx)) & 0xFFu; }
