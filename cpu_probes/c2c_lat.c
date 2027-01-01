/* Core-to-core ping-pong latency via a pair of atomics.
 *
 * Thread A sits on --cpu-a, thread B on --cpu-b. Each bounce is one
 * store by one core observed by the other. Reports ns per one-way hop
 * as half the round-trip.
 */
#include "common.h"

#ifndef _WIN32
#include <pthread.h>
#include <stdatomic.h>
#endif

#ifdef _WIN32
int main(void) {
    printf("{\"probe\": \"c2c_lat\", \"status\": \"wall\", "
           "\"reason\": \"Windows core-to-core probe is not implemented; "
           "use the Linux path\"}\n");
    return 0;
}
#else

struct ping {
    atomic_int turn;
    int hops;
    int cpu_a;
    int cpu_b;
};

static void *worker_b(void *arg) {
    struct ping *p = (struct ping *)arg;
    int i;
    probe_pin_cpu(p->cpu_b);
    for (i = 0; i < p->hops; i++) {
        while (atomic_load_explicit(&p->turn, memory_order_acquire) != 1) {
        }
        atomic_store_explicit(&p->turn, 0, memory_order_release);
    }
    return NULL;
}

int main(int argc, char **argv) {
    int smoke = probe_arg_flag(argc, argv, "--smoke");
    int cpu_a = probe_arg_int(argc, argv, "--cpu-a", 0);
    int cpu_b = probe_arg_int(argc, argv, "--cpu-b", 1);
    int hops = smoke ? 2000 : 200000;
    struct ping p;
    pthread_t th;
    double t0, t1, ns_rt, ns_one;
    int i;
    int ncpu = probe_ncpu();

    if (cpu_b >= ncpu) {
        cpu_b = ncpu > 1 ? 1 : 0;
    }
    if (cpu_a == cpu_b && ncpu > 1) {
        cpu_b = (cpu_a + 1) % ncpu;
    }

    atomic_init(&p.turn, 0);
    p.hops = hops + 64; /* worker must cover warmup plus timed hops */
    p.cpu_a = cpu_a;
    p.cpu_b = cpu_b;

    probe_pin_cpu(cpu_a);
    if (pthread_create(&th, NULL, worker_b, &p) != 0) {
        printf("{\"probe\": \"c2c_lat\", \"status\": \"wall\", "
               "\"reason\": \"pthread_create failed\"}\n");
        return 0;
    }

    /* Warm handshake. */
    for (i = 0; i < 64; i++) {
        atomic_store_explicit(&p.turn, 1, memory_order_release);
        while (atomic_load_explicit(&p.turn, memory_order_acquire) != 0) {
        }
    }

    t0 = probe_now_ns();
    for (i = 0; i < hops; i++) {
        atomic_store_explicit(&p.turn, 1, memory_order_release);
        while (atomic_load_explicit(&p.turn, memory_order_acquire) != 0) {
        }
    }
    t1 = probe_now_ns();
    pthread_join(th, NULL);

    ns_rt = (t1 - t0) / (double)hops;
    ns_one = ns_rt / 2.0;
    printf("{\n");
    printf("  \"probe\": \"c2c_lat\",\n");
    printf("  \"cpu_a\": %d,\n", cpu_a);
    printf("  \"cpu_b\": %d,\n", cpu_b);
    printf("  \"smoke\": %s,\n", smoke ? "true" : "false");
    printf("  \"hops\": %d,\n", hops);
    printf("  \"round_trip_ns\": %.6f,\n", ns_rt);
    printf("  \"one_way_ns\": %.6f\n", ns_one);
    printf("}\n");
    return 0;
}
#endif
