#!/bin/bash
# C1 premise re-check (audit §6.3): before the harness's first PC run, take
# one fresh look for an FP8 entry point in the built Vulkan stack. If one has
# appeared (driver update, new llama.cpp build), the cluster's premise dies
# and the native lane gets graded against this harness instead.
# Run on the PC. Read-only.
echo "== vulkan device extensions (float8/fp8) =="
vulkaninfo 2>/dev/null | grep -iE 'float8|fp8|shader_float' | head
echo "== libggml-vulkan symbols =="
for so in ~/wave4-llama/build/bin/libggml-vulkan.so /usr/lib/libggml-vulkan.so; do
  [ -f "$so" ] && { echo "-- $so"; nm -D "$so" 2>/dev/null | grep -iE 'fp8|float8' | head; }
done
echo "== libvulkan / RADV strings =="
for so in /usr/lib/x86_64-linux-gnu/libvulkan_radeon.so /usr/lib/libvulkan.so.1; do
  [ -f "$so" ] && { echo "-- $so"; strings "$so" 2>/dev/null | grep -iE 'shaderFloat8|VK_KHR_shader_float8' | sort -u | head; }
done
echo "== glslang / spirv tools =="
which glslangValidator glslc 2>/dev/null
echo "premise check done (no output above the headers = premise stands)"
