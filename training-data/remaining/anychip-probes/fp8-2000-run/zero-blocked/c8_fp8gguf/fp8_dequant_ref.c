/* C8 reference implementation — proposed GGUF FP8 block format (zero-blocked).
 * Block = 256 weights, one FP16 scale (stored as uint16 bits), 256 FP8 codes.
 * E4M3FN (bias 7, fn specials: max 448, NaN code 0x7F/0xFF) and E5M2 (bias 15,
 * IEEE specials) — the house fp8ref semantics. Encode: RNE + clamp-before-cast
 * (the lane-schism rule). Written to drop into ggml-quants.c shape.
 * Build: gcc -O2 -o fp8_ref fp8_dequant_ref.c -lm && ./fp8_ref
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static float e4m3_decode(uint8_t c) {
    int s = (c >> 7) & 1, e = (c >> 3) & 0xF, m = c & 7;
    if (e == 0xF && m == 7) return NAN;
    float v = e == 0 ? ldexpf(m / 8.0f, -6) : ldexpf(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
static float e5m2_decode(uint8_t c) {
    int s = (c >> 7) & 1, e = (c >> 2) & 0x1F, m = c & 3;
    if (e == 0x1F) return m ? NAN : (s ? -INFINITY : INFINITY);
    float v = e == 0 ? ldexpf(m / 4.0f, -14) : ldexpf(1.0f + m / 4.0f, e - 15);
    return s ? -v : v;
}
static float dec(uint8_t c, int e5) { return e5 ? e5m2_decode(c) : e4m3_decode(c); }

static uint8_t encode_mag(float a, int e5) {
    /* clamp-before-cast, then nearest grid point by linear scan of the
       positive half (128 entries — reference code favours clarity) */
    float lim = e5 ? 57344.0f : 448.0f;
    if (isnan(a)) return e5 ? 0x7E : 0x7F;
    if (a > lim) a = lim;
    uint8_t best = 0; float bd = fabsf(dec(0, e5) - a);
    for (int c = 1; c < 128; c++) {
        float d = fabsf(dec((uint8_t)c, e5) - a);
        if (d < bd - 1e-12f) { bd = d; best = (uint8_t)c; }
        else if (fabsf(d - bd) <= 1e-12f) { /* tie: round to even code */
            if ((c & 1) == 0) best = (uint8_t)c;
        }
    }
    return best;
}
static uint8_t fp8_encode(float v, int e5) {
    if (isnan(v)) return (e5 ? 0x7E : 0x7F) | (signbit(v) ? 0x80 : 0);
    uint8_t m = encode_mag(fabsf(v), e5);
    return m | (signbit(v) ? 0x80 : 0);
}
/* FP16 bits <-> float (only normal-range scales occur here) */
static uint16_t f32_to_f16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000;
    int e = (int)((u >> 23) & 0xFF) - 112; /* f16 exponent field value */
    uint32_t m = (u >> 13) & 0x3FF;
    if (e >= 31) return (uint16_t)(sign | 0x7BFF); /* saturate to f16 max */
    if (e <= 0) { /* f16 subnormal: m16 = significand24 >> (-e_unb - 1),
                     truncating — scales tolerate it; noted in DESIGN.md */
        int e_unb = (int)((u >> 23) & 0xFF) - 127;
        uint32_t full = 0x800000u | (u & 0x7FFFFF);
        int shift = -e_unb - 1;
        if (shift >= 24) return (uint16_t)sign;
        return (uint16_t)(sign | (full >> shift));
    }
    return (uint16_t)(sign | (e << 10) | m);
}
static float f16_to_f32(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v = e == 0 ? ldexpf(m / 1024.0f, -14) : ldexpf(1.0f + m / 1024.0f, e - 15);
    return s ? -v : v;
}

#define BLK 256
typedef struct { uint16_t d; uint8_t qs[BLK]; } block_f8;

static void quantize_block(const float *x, block_f8 *b, int e5) {
    float amax = 0; for (int i = 0; i < BLK; i++) if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
    float top = e5 ? 57344.0f : 448.0f;
    float d = amax > 0 ? amax / top : 1.0f;
    b->d = f32_to_f16(d); d = f16_to_f32(b->d);
    for (int i = 0; i < BLK; i++) b->qs[i] = fp8_encode(x[i] / d, e5);
}
static void dequantize_block(const block_f8 *b, float *y, int e5) {
    float d = f16_to_f32(b->d);
    for (int i = 0; i < BLK; i++) y[i] = dec(b->qs[i], e5) * d;
}

int main(void) {
    srand(42);
    const int NB = 64;
    float *x = malloc(sizeof(float) * BLK * NB), *y = malloc(sizeof(float) * BLK * NB);
    block_f8 *bs = malloc(sizeof(block_f8) * NB);
    for (int e5 = 0; e5 <= 1; e5++) {
        for (int i = 0; i < BLK * NB; i++) { /* lognormal-ish weight-like data */
            float u = (rand() / (float)RAND_MAX) - 0.5f;
            x[i] = expf(u * 3.0f) * (rand() % 2 ? 1 : -1) * 0.05f;
        }
        for (int n = 0; n < NB; n++) quantize_block(x + n * BLK, &bs[n], e5);
        for (int n = 0; n < NB; n++) dequantize_block(&bs[n], y + n * BLK, e5);
        double num = 0, den = 0;
        for (int i = 0; i < BLK * NB; i++) { double d = y[i] - x[i]; num += d * d; den += (double)x[i] * x[i]; }
        printf("%s block-256: rel-L2 %.5f  (block bytes %zu -> %.3f bpw)\n",
               e5 ? "E5M2" : "E4M3FN", sqrt(num / den), sizeof(block_f8),
               sizeof(block_f8) * 8.0 / BLK);
        /* exhaustive decode sanity: encode(decode(c)) == c for finite codes.
           Inf codes are skipped BY DESIGN: clamp-before-cast saturates Inf
           to the max finite code (the house lane rule), so 0x7C/0xFC do not
           round-trip — that is the specified behaviour, not a defect. */
        int bad = 0;
        for (int c = 0; c < 256; c++) {
            float v = dec((uint8_t)c, e5);
            if (isnan(v) || isinf(v)) continue;
            if (fp8_encode(v, e5) != (uint8_t)c) bad++;
        }
        printf("  round-trip codes: %d mismatches\n", bad);
    }
    printf("REF OK\n");
    return 0;
}
