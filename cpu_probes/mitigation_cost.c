/* Workload timings used to cost security mitigations.
 *
 * The Python harness records /sys/devices/system/cpu/vulnerabilities
 * and can compare two runs. This binary only times:
 *   - getpid syscall loop (kernel entry)
 *   - indirect call loop
 *   - array-index load loop
 * Mitigation on/off is an owner step (reboot with a different cmdline).
 */
#include "common.h"

#ifdef _WIN32
int main(void) {
    printf("{\"probe\": \"mitigation_cost\", \"status\": \"wall\", "
           "\"reason\": \"Windows mitigation-cost probe is not implemented; "
           "Linux sysfs vulnerabilities path is required\"}\n");
    return 0;
}
#else
#include <unistd.h>

typedef int (*fn_t)(int);

static int fn_a(int x) { return x + 1; }
static int fn_b(int x) { return x + 3; }

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu = probe_arg_int(argc, argv, "--cpu", 0);
    uint64_t iters = smoke ? 20000ULL : 2000000ULL;
    uint64_t i;
    double t0, t1, ns_sys, ns_indirect, ns_index;
    volatile int sink = 0;
    fn_t fns[2];
    int idx_buf[256];
    int idx;

    probe_pin_cpu(cpu);
    fns[0] = fn_a;
    fns[1] = fn_b;
    for (idx = 0; idx < 256; idx++) {
        idx_buf[idx] = idx;
    }

    t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        sink += (int)getpid();
    }
    t1 = probe_now_ns();
    ns_sys = (t1 - t0) / (double)iters;

    t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        sink += fns[i & 1]((int)i);
    }
    t1 = probe_now_ns();
    ns_indirect = (t1 - t0) / (double)iters;

    t0 = probe_now_ns();
    for (i = 0; i < iters; i++) {
        sink += idx_buf[i & 255];
    }
    t1 = probe_now_ns();
    ns_index = (t1 - t0) / (double)iters;

    printf("{\n");
    printf("  \"probe\": \"mitigation_cost\",\n");
    printf("  \"cpu\": %d,\n", cpu);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"iters\": %llu,\n", (unsigned long long)iters);
    printf("  \"syscall_ns\": %.6f,\n", ns_sys);
    printf("  \"indirect_ns\": %.6f,\n", ns_indirect);
    printf("  \"index_ns\": %.6f,\n", ns_index);
    printf("  \"sink\": %d\n", sink);
    printf("}\n");
    return 0;
}
#endif
