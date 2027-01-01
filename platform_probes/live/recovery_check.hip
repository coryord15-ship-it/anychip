// Non-destructive recovery check: small H2D/D2H memcpy after a reset.
// Hang/reset induction is not in this file. Destructive tests stay opt-in.
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
  int count = 0;
  hipError_t st = hipGetDeviceCount(&count);
  if (st != hipSuccess || count <= 0) {
    std::printf("recovered=no\n");
    std::printf("reason=no_device\n");
    return 1;
  }
  int* d = nullptr;
  int h = 0;
  int src = 7;
  if (hipMalloc(&d, sizeof(int)) != hipSuccess) {
    std::printf("recovered=no\n");
    std::printf("reason=malloc\n");
    return 1;
  }
  if (hipMemcpy(d, &src, sizeof(int), hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(&h, d, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
    std::printf("recovered=no\n");
    std::printf("reason=memcpy\n");
    hipFree(d);
    return 1;
  }
  hipFree(d);
  std::printf("memcpy_ok=%s\n", h == 7 ? "yes" : "no");
  std::printf("recovered=%s\n", h == 7 ? "yes" : "no");
  return h == 7 ? 0 : 1;
}
