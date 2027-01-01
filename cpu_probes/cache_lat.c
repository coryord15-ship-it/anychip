/* Pointer-chase latency by working-set size.
 *
 * Builds a random cycle through a buffer of the requested size and
 * walks it. Latency is nanoseconds per load. Pin with --cpu.
 */
#include "common.h"

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu = probe_arg_int(argc, argv, "--cpu", 0);
    int bytes = probe_arg_int(argc, argv, "--bytes", smoke ? 32768 : 1048576);
    int stride = probe_arg_int(argc, argv, "--stride", 64);
    int walks;
    size_t n, i;
    size_t *next;
    size_t idx;
    uint64_t rng = 1;
    double t0, t1, ns;
    uint64_t c0, c1;

    if (bytes < stride * 4) {
        bytes = stride * 4;
    }
    n = (size_t)bytes / (size_t)stride;
    walks = smoke ? 20000 : 2000000;
    probe_pin_cpu(cpu);

    {
        size_t bytes_alloc = n * sizeof(size_t);
        if (bytes_alloc % 64) {
            bytes_alloc += 64 - (bytes_alloc % 64);
        }
        next = (size_t *)aligned_alloc(64, bytes_alloc);
    }
    if (!next) {
        printf("{\"probe\": \"cache_lat\", \"status\": \"wall\", "
               "\"reason\": \"alloc failed\"}\n");
        return 0;
    }
    for (i = 0; i < n; i++) {
        next[i] = i;
    }
    for (i = n - 1; i > 0; i--) {
        size_t j = (size_t)(splitmix64(&rng) % (i + 1));
        size_t tmp = next[i];
        next[i] = next[j];
        next[j] = tmp;
    }
    /* Convert permutation into a cycle by linking next[perm[i]] = perm[i+1]. */
    {
        size_t bytes_alloc = n * sizeof(size_t);
        size_t *cycle;
        if (bytes_alloc % 64) {
            bytes_alloc += 64 - (bytes_alloc % 64);
        }
        cycle = (size_t *)aligned_alloc(64, bytes_alloc);
        if (!cycle) {
            free(next);
            printf("{\"probe\": \"cache_lat\", \"status\": \"wall\", "
                   "\"reason\": \"alloc failed\"}\n");
            return 0;
        }
        for (i = 0; i < n - 1; i++) {
            cycle[next[i]] = next[i + 1];
        }
        cycle[next[n - 1]] = next[0];
        free(next);
        next = cycle;
    }

    idx = 0;
    for (i = 0; i < n; i++) {
        idx = next[idx];
    }

    c0 = probe_rdtsc_start();
    t0 = probe_now_ns();
    for (i = 0; i < (size_t)walks; i++) {
        idx = next[idx];
    }
    t1 = probe_now_ns();
    c1 = probe_rdtsc_end();

    ns = (t1 - t0) / (double)walks;
    printf("{\n");
    printf("  \"probe\": \"cache_lat\",\n");
    printf("  \"cpu\": %d,\n", cpu);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"bytes\": %d,\n", bytes);
    printf("  \"stride\": %d,\n", stride);
    printf("  \"nodes\": %zu,\n", n);
    printf("  \"walks\": %d,\n", walks);
    printf("  \"ns_per_load\": %.6f,\n", ns);
    printf("  \"cycles_per_load\": %.6f,\n",
           (double)(c1 - c0) / (double)walks);
    printf("  \"sink\": %zu\n", idx);
    printf("}\n");
    free(next);
    return 0;
}
