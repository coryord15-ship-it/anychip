/* Shared helpers for AnyChip CPU probes. Linux is the primary path.
 * Windows can compile the same sources with a documented subset
 * (no sysfs clocks, no pthread pin via sched_setaffinity).
 *
 * Output is one JSON object on stdout. Numbers are measured on the
 * host that ran the binary. They are never labelled as 9900X3D
 * measurements unless the Python harness says so after reading the
 * host identity.
 */
#ifndef ANYCHIP_CPU_PROBE_COMMON_H
#define ANYCHIP_CPU_PROBE_COMMON_H

#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <x86intrin.h>
#endif

static inline uint64_t probe_rdtsc_start(void) {
#if defined(__x86_64__) || defined(__i386__)
    _mm_lfence();
    uint64_t t = __rdtsc();
    _mm_lfence();
    return t;
#else
    return 0;
#endif
}

static inline uint64_t probe_rdtsc_end(void) {
#if defined(__x86_64__) || defined(__i386__)
    unsigned aux;
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
#else
    return 0;
#endif
}

static inline double probe_now_ns(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1e9 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
}

static inline int probe_pin_cpu(int cpu) {
    if (cpu < 0) {
        return 0;
    }
#ifdef _WIN32
    DWORD_PTR mask = (DWORD_PTR)1 << cpu;
    return SetThreadAffinityMask(GetCurrentThread(), mask) ? 0 : -1;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu;
    return -1;
#endif
}

static inline int probe_ncpu(void) {
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (int)info.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

static inline int probe_has_avx2(void) {
#if defined(__x86_64__) || defined(__i386__)
    unsigned eax, ebx, ecx, edx;
    eax = 7; ecx = 0;
    __asm__ volatile("cpuid"
                     : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(eax), "c"(ecx));
    return (ebx & (1u << 5)) ? 1 : 0;
#else
    return 0;
#endif
}

static inline int probe_has_avx512f(void) {
#if defined(__x86_64__) || defined(__i386__)
    unsigned eax, ebx, ecx, edx;
    eax = 7; ecx = 0;
    __asm__ volatile("cpuid"
                     : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(eax), "c"(ecx));
    return (ebx & (1u << 16)) ? 1 : 0;
#else
    return 0;
#endif
}

static inline int probe_arg_int(int argc, char **argv, const char *key, int fallback) {
    int i;
    for (i = 1; i < argc - 1; i++) {
        if (strcmp(argv[i], key) == 0) {
            return atoi(argv[i + 1]);
        }
    }
    return fallback;
}

static inline int probe_arg_flag(int argc, char **argv, const char *key) {
    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], key) == 0) {
            return 1;
        }
    }
    return 0;
}

static inline void probe_json_escape(const char *in, char *out, size_t n) {
    size_t j = 0;
    if (!in) {
        in = "";
    }
    for (; *in && j + 2 < n; in++) {
        if (*in == '"' || *in == '\\') {
            out[j++] = '\\';
        }
        if ((unsigned char)*in < 0x20) {
            continue;
        }
        out[j++] = *in;
    }
    out[j] = 0;
}

#endif
