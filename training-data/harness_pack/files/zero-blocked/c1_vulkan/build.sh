#!/bin/bash
# C1 build: shaders -> SPIR-V, host -> binary. Run from this directory.
set -e
cd "$(dirname "$0")"
for s in fp8_gemm fp8_convert fp8_accum; do
  glslangValidator -V "$s.comp" -I. -o "$s.spv"
done
gcc -O2 -Wall -o vk_host vk_host.c -lvulkan -lm
echo "BUILD OK: ./vk_host [device_index]"
