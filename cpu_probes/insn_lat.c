/* uops.info-style instruction latency and throughput microbenchmarks.
 *
 * Latency: dependent chain of the instruction under test.
 * Throughput: independent chains so the core can overlap work.
 * Results are cycles/instruction from rdtsc. Smoke mode uses a short
 * iteration count so CI finishes quickly.
 */
#include "common.h"

#if defined(__x86_64__) || defined(__i386__)

#define UNROLL 8

typedef uint64_t (*bench_fn)(uint64_t iters);

static uint64_t bench_add_lat(uint64_t iters) {
    uint64_t x = 1, y = 3;
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            "add %1, %0\n\t"
            : "+r"(x)
            : "r"(y));
    }
    uint64_t t1 = probe_rdtsc_end();
    if (x == 0) {
        fprintf(stderr, "keep %llu\n", (unsigned long long)x);
    }
    return t1 - t0;
}

static uint64_t bench_add_tp(uint64_t iters) {
    uint64_t a = 1, b = 2, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8, y = 3;
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "add %8, %0\n\t"
            "add %8, %1\n\t"
            "add %8, %2\n\t"
            "add %8, %3\n\t"
            "add %8, %4\n\t"
            "add %8, %5\n\t"
            "add %8, %6\n\t"
            "add %8, %7\n\t"
            : "+r"(a), "+r"(b), "+r"(c), "+r"(d),
              "+r"(e), "+r"(f), "+r"(g), "+r"(h)
            : "r"(y));
    }
    uint64_t t1 = probe_rdtsc_end();
    if ((a ^ b ^ c ^ d ^ e ^ f ^ g ^ h) == 0) {
        fprintf(stderr, "keep\n");
    }
    return t1 - t0;
}

static uint64_t bench_imul_lat(uint64_t iters) {
    uint64_t x = 3, y = 5;
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            "imul %1, %0\n\t"
            : "+r"(x)
            : "r"(y));
    }
    uint64_t t1 = probe_rdtsc_end();
    if (x == 0) {
        fprintf(stderr, "keep %llu\n", (unsigned long long)x);
    }
    return t1 - t0;
}

static uint64_t bench_imul_tp(uint64_t iters) {
    uint64_t a = 3, b = 5, c = 7, d = 9, e = 11, f = 13, g = 15, h = 17, y = 3;
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "imul %8, %0\n\t"
            "imul %8, %1\n\t"
            "imul %8, %2\n\t"
            "imul %8, %3\n\t"
            "imul %8, %4\n\t"
            "imul %8, %5\n\t"
            "imul %8, %6\n\t"
            "imul %8, %7\n\t"
            : "+r"(a), "+r"(b), "+r"(c), "+r"(d),
              "+r"(e), "+r"(f), "+r"(g), "+r"(h)
            : "r"(y));
    }
    uint64_t t1 = probe_rdtsc_end();
    if ((a | b | c | d | e | f | g | h) == 0) {
        fprintf(stderr, "keep\n");
    }
    return t1 - t0;
}

static uint64_t bench_xor_lat(uint64_t iters) {
    uint64_t x = 1, y = 0x9e3779b97f4a7c15ULL;
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        __asm__ volatile(
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            "xor %1, %0\n\t"
            : "+r"(x)
            : "r"(y));
    }
    uint64_t t1 = probe_rdtsc_end();
    if (x == 0) {
        fprintf(stderr, "keep\n");
    }
    return t1 - t0;
}

#ifdef __AVX2__
static uint64_t bench_vfmadd_ymm_lat(uint64_t iters) {
    __m256d x = _mm256_set1_pd(1.0000001);
    __m256d y = _mm256_set1_pd(1.0000002);
    __m256d z = _mm256_set1_pd(0.0000001);
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
    }
    uint64_t t1 = probe_rdtsc_end();
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return t1 - t0;
}

static uint64_t bench_vfmadd_ymm_tp(uint64_t iters) {
    __m256d a = _mm256_set1_pd(1.01);
    __m256d b = _mm256_set1_pd(1.02);
    __m256d c = _mm256_set1_pd(1.03);
    __m256d d = _mm256_set1_pd(1.04);
    __m256d y = _mm256_set1_pd(1.0000002);
    __m256d z = _mm256_set1_pd(0.0000001);
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        a = _mm256_fmadd_pd(a, y, z);
        b = _mm256_fmadd_pd(b, y, z);
        c = _mm256_fmadd_pd(c, y, z);
        d = _mm256_fmadd_pd(d, y, z);
        a = _mm256_fmadd_pd(a, y, z);
        b = _mm256_fmadd_pd(b, y, z);
        c = _mm256_fmadd_pd(c, y, z);
        d = _mm256_fmadd_pd(d, y, z);
    }
    uint64_t t1 = probe_rdtsc_end();
    volatile double sink = ((double *)&a)[0] + ((double *)&d)[0];
    (void)sink;
    return t1 - t0;
}

static uint64_t bench_vaddpd_ymm_lat(uint64_t iters) {
    __m256d x = _mm256_set1_pd(1.0);
    __m256d y = _mm256_set1_pd(0.0000001);
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
        x = _mm256_add_pd(x, y);
    }
    uint64_t t1 = probe_rdtsc_end();
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return t1 - t0;
}
#endif

#ifdef __AVX512F__
__attribute__((target("avx512f")))
static uint64_t bench_vfmadd_zmm_lat(uint64_t iters) {
    __m512d x = _mm512_set1_pd(1.0000001);
    __m512d y = _mm512_set1_pd(1.0000002);
    __m512d z = _mm512_set1_pd(0.0000001);
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
    }
    uint64_t t1 = probe_rdtsc_end();
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return t1 - t0;
}

__attribute__((target("avx512f")))
static uint64_t bench_vfmadd_zmm_tp(uint64_t iters) {
    __m512d a = _mm512_set1_pd(1.01);
    __m512d b = _mm512_set1_pd(1.02);
    __m512d c = _mm512_set1_pd(1.03);
    __m512d d = _mm512_set1_pd(1.04);
    __m512d y = _mm512_set1_pd(1.0000002);
    __m512d z = _mm512_set1_pd(0.0000001);
    uint64_t i;
    uint64_t t0 = probe_rdtsc_start();
    for (i = 0; i < iters; i++) {
        a = _mm512_fmadd_pd(a, y, z);
        b = _mm512_fmadd_pd(b, y, z);
        c = _mm512_fmadd_pd(c, y, z);
        d = _mm512_fmadd_pd(d, y, z);
        a = _mm512_fmadd_pd(a, y, z);
        b = _mm512_fmadd_pd(b, y, z);
        c = _mm512_fmadd_pd(c, y, z);
        d = _mm512_fmadd_pd(d, y, z);
    }
    uint64_t t1 = probe_rdtsc_end();
    volatile double sink = ((double *)&a)[0] + ((double *)&d)[0];
    (void)sink;
    return t1 - t0;
}
#endif

static void emit_row(const char *name, const char *kind, uint64_t cycles,
                     uint64_t insns, int *first) {
    double cpi = insns ? (double)cycles / (double)insns : 0.0;
    if (!*first) {
        printf(",\n");
    }
    *first = 0;
    printf("    {\"insn\": \"%s\", \"kind\": \"%s\", \"cycles\": %llu, "
           "\"insns\": %llu, \"cycles_per_insn\": %.6f}",
           name, kind, (unsigned long long)cycles, (unsigned long long)insns, cpi);
}

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu = probe_arg_int(argc, argv, "--cpu", 0);
    uint64_t iters = smoke ? 20000ULL : 2000000ULL;
    uint64_t insns = iters * UNROLL;
    int first = 1;
    int avx2 = probe_has_avx2();
    int avx512 = probe_has_avx512f();

    probe_pin_cpu(cpu);

    /* Warm the core so the first timed loop is not a cold-start sample. */
    (void)bench_add_lat(iters / 8 + 1);

    printf("{\n");
    printf("  \"probe\": \"insn_lat\",\n");
    printf("  \"cpu\": %d,\n", cpu);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"iters\": %llu,\n", (unsigned long long)iters);
    printf("  \"unroll\": %d,\n", UNROLL);
    printf("  \"avx2\": %s,\n", avx2 ? "true" : "false");
    printf("  \"avx512f\": %s,\n", avx512 ? "true" : "false");
    printf("  \"rows\": [\n");

    emit_row("add_r64_r64", "latency", bench_add_lat(iters), insns, &first);
    emit_row("add_r64_r64", "throughput", bench_add_tp(iters), insns, &first);
    emit_row("imul_r64_r64", "latency", bench_imul_lat(iters), insns, &first);
    emit_row("imul_r64_r64", "throughput", bench_imul_tp(iters), insns, &first);
    emit_row("xor_r64_r64", "latency", bench_xor_lat(iters), insns, &first);

#ifdef __AVX2__
    if (avx2) {
        emit_row("vfmadd231pd_ymm", "latency", bench_vfmadd_ymm_lat(iters), insns, &first);
        emit_row("vfmadd231pd_ymm", "throughput", bench_vfmadd_ymm_tp(iters), insns, &first);
        emit_row("vaddpd_ymm", "latency", bench_vaddpd_ymm_lat(iters), insns, &first);
    }
#endif
#ifdef __AVX512F__
    if (avx512) {
        emit_row("vfmadd231pd_zmm", "latency", bench_vfmadd_zmm_lat(iters), insns, &first);
        emit_row("vfmadd231pd_zmm", "throughput", bench_vfmadd_zmm_tp(iters), insns, &first);
    }
#endif

    printf("\n  ]\n}\n");
    return 0;
}

#else
int main(void) {
    printf("{\"probe\": \"insn_lat\", \"status\": \"wall\", "
           "\"reason\": \"x86_64 required\"}\n");
    return 0;
}
#endif
