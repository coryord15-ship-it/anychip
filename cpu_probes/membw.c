/* Read / write / copy bandwidth over a working set. GB/s, 1 GB = 1e9 bytes. */
#include "common.h"

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu = probe_arg_int(argc, argv, "--cpu", 0);
    int bytes = probe_arg_int(argc, argv, "--bytes", smoke ? 262144 : 67108864);
    int reps = smoke ? 8 : 32;
    double *a, *b;
    size_t n, i, r;
    double t0, t1, seconds, gbs_read, gbs_write, gbs_copy;
    volatile double sink = 0.0;

    if (bytes < 4096) {
        bytes = 4096;
    }
    n = (size_t)bytes / sizeof(double);
    probe_pin_cpu(cpu);
    {
        size_t bytes_alloc = n * sizeof(double);
        if (bytes_alloc % 64) {
            bytes_alloc += 64 - (bytes_alloc % 64);
        }
        a = (double *)aligned_alloc(64, bytes_alloc);
        b = (double *)aligned_alloc(64, bytes_alloc);
    }
    if (!a || !b) {
        printf("{\"probe\": \"membw\", \"status\": \"wall\", "
               "\"reason\": \"alloc failed\"}\n");
        free(a);
        free(b);
        return 0;
    }
    for (i = 0; i < n; i++) {
        a[i] = (double)(i & 255);
        b[i] = 1.0;
    }

    t0 = probe_now_ns();
    for (r = 0; r < (size_t)reps; r++) {
        double sum = 0.0;
        for (i = 0; i < n; i++) {
            sum += a[i];
        }
        sink += sum;
    }
    t1 = probe_now_ns();
    seconds = (t1 - t0) / 1e9;
    gbs_read = seconds > 0 ? ((double)bytes * (double)reps / seconds) / 1e9 : 0.0;

    t0 = probe_now_ns();
    for (r = 0; r < (size_t)reps; r++) {
        for (i = 0; i < n; i++) {
            a[i] = (double)r;
        }
    }
    t1 = probe_now_ns();
    seconds = (t1 - t0) / 1e9;
    gbs_write = seconds > 0 ? ((double)bytes * (double)reps / seconds) / 1e9 : 0.0;

    t0 = probe_now_ns();
    for (r = 0; r < (size_t)reps; r++) {
        memcpy(b, a, (size_t)bytes);
        sink += b[r % n];
    }
    t1 = probe_now_ns();
    seconds = (t1 - t0) / 1e9;
    gbs_copy = seconds > 0 ? ((double)bytes * (double)reps / seconds) / 1e9 : 0.0;

    printf("{\n");
    printf("  \"probe\": \"membw\",\n");
    printf("  \"cpu\": %d,\n", cpu);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"bytes\": %d,\n", bytes);
    printf("  \"reps\": %d,\n", reps);
    printf("  \"read_gbs\": %.6f,\n", gbs_read);
    printf("  \"write_gbs\": %.6f,\n", gbs_write);
    printf("  \"copy_gbs\": %.6f,\n", gbs_copy);
    printf("  \"sink\": %.6f\n", sink);
    printf("}\n");
    free(a);
    free(b);
    return 0;
}
