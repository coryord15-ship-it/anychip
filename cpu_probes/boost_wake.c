/* Wake latency, clock ramp, and sustained clocks by load type.
 *
 * Wake latency: sleep, then time until a short integer burst finishes
 * relative to the same burst without sleep.
 * Clock ramp: sample --clock-file while an integer load runs.
 * Sustained: run integer, AVX2, AVX-512 (if present), and memory
 * loads and record elapsed ns plus the clock file after each.
 */
#include "common.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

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

static void sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    usleep((useconds_t)ms * 1000);
#endif
}

static double integer_burst(uint64_t iters) {
    uint64_t x = 1, y = 3, i;
    double t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        __asm__ volatile("add %1, %0" : "+r"(x) : "r"(y));
    }
    if (x == 0) {
        fprintf(stderr, "keep\n");
    }
    return probe_now_ns() - t0;
}

#ifdef __AVX2__
static double avx2_burst(uint64_t iters) {
    __m256d x = _mm256_set1_pd(1.0000001);
    __m256d y = _mm256_set1_pd(1.0000002);
    __m256d z = _mm256_set1_pd(0.0000001);
    uint64_t i;
    double t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        x = _mm256_fmadd_pd(x, y, z);
    }
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return probe_now_ns() - t0;
}
#endif

#ifdef __AVX512F__
__attribute__((target("avx512f")))
static double avx512_burst(uint64_t iters) {
    __m512d x = _mm512_set1_pd(1.0000001);
    __m512d y = _mm512_set1_pd(1.0000002);
    __m512d z = _mm512_set1_pd(0.0000001);
    uint64_t i;
    double t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        x = _mm512_fmadd_pd(x, y, z);
    }
    volatile double sink = ((double *)&x)[0];
    (void)sink;
    return probe_now_ns() - t0;
}
#endif

static double memory_burst(size_t bytes, int reps) {
    char *buf = (char *)malloc(bytes);
    int r;
    size_t i;
    double t0;
    if (!buf) {
        return -1.0;
    }
    t0 = probe_now_ns();
    for (r = 0; r < reps; r++) {
        for (i = 0; i < bytes; i += 64) {
            buf[i] = (char)(buf[i] + 1);
        }
    }
    {
        double dt = probe_now_ns() - t0;
        free(buf);
        return dt;
    }
}

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu = probe_arg_int(argc, argv, "--cpu", 0);
    const char *clock_path = NULL;
    int i;
    uint64_t burst = smoke ? 200000ULL : 5000000ULL;
    uint64_t sustain = smoke ? 400000ULL : 20000000ULL;
    int idle_ms = smoke ? 50 : 500;
    double hot_ns, wake_ns, wake_delta;
    long khz_idle, khz_ramp1, khz_ramp2, khz_int, khz_avx2 = -1, khz_avx512 = -1, khz_mem;
    double ns_int, ns_avx2 = -1.0, ns_avx512 = -1.0, ns_mem;
    int avx2 = probe_has_avx2();
    int avx512 = probe_has_avx512f();

    for (i = 1; i < argc - 1; i++) {
        if (strcmp(argv[i], "--clock-file") == 0) {
            clock_path = argv[i + 1];
        }
    }

    probe_pin_cpu(cpu);
    khz_idle = read_khz_file(clock_path);

    hot_ns = integer_burst(burst);
    sleep_ms(idle_ms);
    wake_ns = integer_burst(burst);
    wake_delta = wake_ns - hot_ns;

    /* Clock ramp samples during a longer integer load. */
    (void)integer_burst(sustain / 4);
    khz_ramp1 = read_khz_file(clock_path);
    (void)integer_burst(sustain / 2);
    khz_ramp2 = read_khz_file(clock_path);

    ns_int = integer_burst(sustain);
    khz_int = read_khz_file(clock_path);
#ifdef __AVX2__
    if (avx2) {
        ns_avx2 = avx2_burst(sustain);
        khz_avx2 = read_khz_file(clock_path);
    }
#endif
#ifdef __AVX512F__
    if (avx512) {
        ns_avx512 = avx512_burst(sustain);
        khz_avx512 = read_khz_file(clock_path);
    }
#endif
    ns_mem = memory_burst(smoke ? 262144 : 8388608, smoke ? 4 : 16);
    khz_mem = read_khz_file(clock_path);

    printf("{\n");
    printf("  \"probe\": \"boost_wake\",\n");
    printf("  \"cpu\": %d,\n", cpu);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"idle_ms\": %d,\n", idle_ms);
    printf("  \"hot_burst_ns\": %.3f,\n", hot_ns);
    printf("  \"wake_burst_ns\": %.3f,\n", wake_ns);
    printf("  \"wake_delta_ns\": %.3f,\n", wake_delta);
    printf("  \"clock_khz_idle\": %ld,\n", khz_idle);
    printf("  \"clock_khz_ramp_early\": %ld,\n", khz_ramp1);
    printf("  \"clock_khz_ramp_late\": %ld,\n", khz_ramp2);
    printf("  \"integer_ns\": %.3f,\n", ns_int);
    printf("  \"clock_khz_after_integer\": %ld,\n", khz_int);
    if (ns_avx2 >= 0) {
        printf("  \"avx2_ns\": %.3f,\n", ns_avx2);
    } else {
        printf("  \"avx2_ns\": null,\n");
    }
    printf("  \"clock_khz_after_avx2\": %ld,\n", khz_avx2);
    if (ns_avx512 >= 0) {
        printf("  \"avx512_ns\": %.3f,\n", ns_avx512);
    } else {
        printf("  \"avx512_ns\": null,\n");
    }
    printf("  \"clock_khz_after_avx512\": %ld,\n", khz_avx512);
    printf("  \"memory_ns\": %.3f,\n", ns_mem);
    printf("  \"clock_khz_after_memory\": %ld\n", khz_mem);
    printf("}\n");
    return 0;
}
