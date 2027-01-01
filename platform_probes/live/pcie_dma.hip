// Host<->device DMA bandwidth and latency. Pinned vs pageable.
// Prints KEY=VALUE lines. Not a measurement until run on the owner GPU.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

#define CHECK(cmd) do { hipError_t e = (cmd); if (e != hipSuccess) { \
  std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), \
               __FILE__, __LINE__); return 1; } } while (0)

static double seconds_now() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static double copy_gbs(void* dst, const void* src, size_t bytes,
                       hipMemcpyKind kind, int reps) {
  CHECK(hipMemcpy(dst, src, bytes, kind));
  CHECK(hipDeviceSynchronize());
  double t0 = seconds_now();
  for (int i = 0; i < reps; ++i) {
    CHECK(hipMemcpy(dst, src, bytes, kind));
  }
  CHECK(hipDeviceSynchronize());
  double dt = seconds_now() - t0;
  if (dt <= 0.0) return 0.0;
  return (double(bytes) * reps / dt) / 1e9;
}

static double copy_latency_us(void* dst, const void* src, size_t bytes,
                              hipMemcpyKind kind, int reps) {
  CHECK(hipMemcpy(dst, src, bytes, kind));
  CHECK(hipDeviceSynchronize());
  double t0 = seconds_now();
  for (int i = 0; i < reps; ++i) {
    CHECK(hipMemcpy(dst, src, bytes, kind));
    CHECK(hipDeviceSynchronize());
  }
  double dt = seconds_now() - t0;
  return (dt / reps) * 1e6;
}

int main(int argc, char** argv) {
  int device = 0;
  size_t bytes = 64ull * 1024ull * 1024ull;
  int reps = 20;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc)
      device = std::atoi(argv[++i]);
  }
  CHECK(hipSetDevice(device));
  hipDeviceProp_t prop{};
  CHECK(hipGetDeviceProperties(&prop, device));
  std::printf("device_name=%s\n", prop.name);
  std::printf("bytes=%zu\n", bytes);

  void* dptr = nullptr;
  CHECK(hipMalloc(&dptr, bytes));

  void* pageable = std::malloc(bytes);
  void* pinned = nullptr;
  CHECK(hipHostMalloc(&pinned, bytes, 0));
  if (!pageable) {
    std::fprintf(stderr, "pageable malloc failed\n");
    return 1;
  }
  std::memset(pageable, 1, bytes);
  std::memset(pinned, 1, bytes);

  double h2d_page = copy_gbs(dptr, pageable, bytes, hipMemcpyHostToDevice, reps);
  double h2d_pin = copy_gbs(dptr, pinned, bytes, hipMemcpyHostToDevice, reps);
  double d2h_page = copy_gbs(pageable, dptr, bytes, hipMemcpyDeviceToHost, reps);
  double d2h_pin = copy_gbs(pinned, dptr, bytes, hipMemcpyDeviceToHost, reps);
  double lat_page = copy_latency_us(dptr, pageable, 4096, hipMemcpyHostToDevice, 50);
  double lat_pin = copy_latency_us(dptr, pinned, 4096, hipMemcpyHostToDevice, 50);

  std::printf("h2d_pageable_gbs=%.6f\n", h2d_page);
  std::printf("h2d_pinned_gbs=%.6f\n", h2d_pin);
  std::printf("d2h_pageable_gbs=%.6f\n", d2h_page);
  std::printf("d2h_pinned_gbs=%.6f\n", d2h_pin);
  std::printf("h2d_pageable_latency_us=%.6f\n", lat_page);
  std::printf("h2d_pinned_latency_us=%.6f\n", lat_pin);

  hipHostFree(pinned);
  std::free(pageable);
  hipFree(dptr);
  return 0;
}
