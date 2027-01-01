/* AVX-512 cost versus AVX2, plus a clock sample around each load.
 *
 * Clock samples come from --clock-khz-file when the Python harness
 * writes sysfs scaling_cur_freq. The C probe itself measures work
 * time and optional clock readings supplied by the harness via
 * --clock-before / --clock-after (kHz). Missing clocks stay null.
 */
#include "common.h"

static long read_khz_file(const char *path) {
    FILE *fh;
    long khz = -1;
    if (!path) {
        return -1;
    }
    fh = fopen(path, "r");
    if (!fh) {
        return -1;
    }
    if (fscanf(fh, "%ld", &khz) != 1) {
        khz = -1;
    }
    fclose(fh);
    return khz;
}

#ifdef __AVX2__
static double run_avx2(uint64_t iters) {
    __m256d x = _mm256_set1_pd(1.0000001);
    __m256d y = _mm256_set1_pd(1.0000002);
    __m256d z = _mm256_set1_pd(0.0000001);
    uint64_t i;
    double t0, t1;
    t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
        x = _mm256_fmadd_pd(x, y, z);
    }
    t1 = probe_now_ns();
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return t1 - t0;
}
#endif

#ifdef __AVX512F__
__attribute__((target("avx512f")))
static double run_avx512(uint64_t iters) {
    __m512d x = _mm512_set1_pd(1.0000001);
    __m512d y = _mm512_set1_pd(1.0000002);
    __m512d z = _mm512_set1_pd(0.0000001);
    uint64_t i;
    double t0, t1;
    t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
        x = _mm512_fmadd_pd(x, y, z);
    }
    t1 = probe_now_ns();
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return t1 - t0;
}
#endif

static double run_scalar(uint64_t iters) {
    double x = 1.0000001, y = 1.0000002, z = 0.0000001;
    uint64_t i;
    double t0, t1;
    t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        x = x * y + z;
        x = x * y + z;
        x = x * y + z;
        x = x * y + z;
    }
    t1 = probe_now_ns();
    if (x == 0.0) {
        fprintf(stderr, "keep\n");
    }
    return t1 - t0;
}

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu = probe_arg_int(argc, argv, "--cpu", 0);
    uint64_t iters = smoke ? 200000ULL : 20000000ULL;
    const char *clock_path = NULL;
    long khz_idle, khz_scalar, khz_avx2 = -1, khz_avx512 = -1;
    double ns_scalar, ns_avx2 = -1.0, ns_avx512 = -1.0;
    int i;
    int avx2 = probe_has_avx2();
    int avx512 = probe_has_avx512f();

    for (i = 1; i < argc - 1; i++) {
        if (strcmp(argv[i], "--clock-file") == 0) {
            clock_path = argv[i + 1];
        }
    }

    probe_pin_cpu(cpu);
    khz_idle = read_khz_file(clock_path);

    ns_scalar = run_scalar(iters);
    khz_scalar = read_khz_file(clock_path);

#ifdef __AVX2__
    if (avx2) {
        ns_avx2 = run_avx2(iters);
        khz_avx2 = read_khz_file(clock_path);
    }
#endif
#ifdef __AVX512F__
    if (avx512) {
        ns_avx512 = run_avx512(iters);
        khz_avx512 = read_khz_file(clock_path);
    }
#endif

    printf("{\n");
    printf("  \"probe\": \"avx512_cost\",\n");
    printf("  \"cpu\": %d,\n", cpu);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"iters\": %llu,\n", (unsigned long long)iters);
    printf("  \"avx2\": %s,\n", avx2 ? "true" : "false");
    printf("  \"avx512f\": %s,\n", avx512 ? "true" : "false");
    printf("  \"scalar_ns\": %.3f,\n", ns_scalar);
    if (ns_avx2 >= 0) {
        printf("  \"avx2_ns\": %.3f,\n", ns_avx2);
    } else {
        printf("  \"avx2_ns\": null,\n");
    }
    if (ns_avx512 >= 0) {
        printf("  \"avx512_ns\": %.3f,\n", ns_avx512);
    } else {
        printf("  \"avx512_ns\": null,\n");
    }
    printf("  \"clock_khz_idle\": %ld,\n", khz_idle);
    printf("  \"clock_khz_after_scalar\": %ld,\n", khz_scalar);
    printf("  \"clock_khz_after_avx2\": %ld,\n", khz_avx2);
    printf("  \"clock_khz_after_avx512\": %ld,\n", khz_avx512);
    if (ns_avx2 > 0 && ns_avx512 > 0) {
        printf("  \"avx512_over_avx2_time\": %.6f\n", ns_avx512 / ns_avx2);
    } else {
        printf("  \"avx512_over_avx2_time\": null\n");
    }
    printf("}\n");
    return 0;
}
