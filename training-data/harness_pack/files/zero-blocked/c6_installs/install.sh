#!/bin/bash
# C6 gated install/build script (zero-blocked). DRY-RUN BY DEFAULT.
#   bash install.sh <item>           -> prints exactly what would run
#   bash install.sh <item> --go      -> runs it (downloads/builds on the PC)
# Tool-shelf rule: nothing downloads without --go, which stands for
# Cory's okay being on record for that item. Run on the PC, in an idle gap.
set -u
ITEM="${1:-}"; GO="${2:-}"
run() { if [ "$GO" = "--go" ]; then echo "+ $*"; eval "$*"; else echo "WOULD RUN: $*"; fi }
case "$ITEM" in
  1917) # profiler that names kernels — check before installing anything
    run 'which rocprofv3 || ls /opt/rocm/bin/rocprof* || true'
    run 'rocprofv3 --version || echo "absent: install rocprofiler-sdk from the ROCm repo"' ;;
  1795) # static llama.cpp from the house tree (no download)
    # CORRECTED Jan 1, 2027 (battery session 1, item BUILT): the source root is
    # ~/wave4-llama/src (not ~/wave4-llama), and GGML_STATIC alone still builds
    # ggml-base shared, which fails the static-CRT link; BUILD_SHARED_LIBS=OFF
    # is required. Proven recipe (92 s build, llama-cli links no project .so):
    run 'cd ~/wave4-llama/src && cmake -B build-static -DGGML_STATIC=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build-static -j8' ;;
  1704|1705) # aiter: FP8 attention (mask / block-sparse probes after build)
    run 'cd ~ && git clone --depth 1 https://github.com/ROCm/aiter.git aiter-build && cd aiter-build && python3 setup.py develop 2>&1 | tail -5'
    run 'grep -rn "fp8\|float8" ~/aiter-build/aiter/ops/attention* 2>/dev/null | head' ;;
  1796|1797|1861) # hipBLASLt source builds in separate prefixes
    run 'cd ~ && git clone --depth 1 --filter=blob:none --sparse https://github.com/ROCm/rocm-libraries.git rocm-libs-src && cd rocm-libs-src && git sparse-checkout set projects/hipblaslt'
    run 'echo "build debug prefix ~/hipblaslt-dbg (1796), assert prefix ~/hipblaslt-assert (1797); 1861 = second instance = the dbg prefix alongside system"' ;;
  1756) # MIOpen source build for FP8 conv
    run 'cd ~ && git clone --depth 1 https://github.com/ROCm/MIOpen.git miopen-src && echo "configure with FP8 support per MIOpen README; long build"' ;;
  1746|1757) # ASAN lane harness
    run 'echo "rebuild lane harness with -fsanitize=address -mxnack into ~/asan-lane; report the result either way (AMD GPU ASAN is xnack-gated)"' ;;
  1580) # unsloth in a SCRATCH venv only
    run 'python3 -m venv ~/unsloth-venv && ~/unsloth-venv/bin/pip install -q unsloth 2>&1 | tail -3' ;;
  *) echo "usage: bash install.sh <1704|1705|1756|1795|1796|1797|1861|1917|1746|1757|1580> [--go]"; exit 2 ;;
esac
[ "$GO" = "--go" ] || echo "(dry run — nothing executed; add --go with Cory's download okay on record)"
