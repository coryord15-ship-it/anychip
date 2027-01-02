#!/bin/bash
# Stage 1 survey job 1: structure inventory (CPU/file only, no GPU work)
pkill -f '[l]lama-server' 2>/dev/null; pkill -f '[g]gml-rpc-server' 2>/dev/null; pkill -f '[l]lama-bench' 2>/dev/null; pkill -f '[l]lama-cli' 2>/dev/null
OUT=~/stage1-survey
mkdir -p "$OUT"
echo "HB start $(date -Is)"
{
echo "=== HOME DIRS ==="
ls -d ~/src/rocm-libraries-1010lt ~/src/rocm-libraries ~/hipblaslt-1010-build ~/hipblaslt-gfx1010-install ~/rocblas-gfx1010-install 2>&1
echo "=== HIPBLASLT TREE TOP ==="
ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/
echo "=== HIPBLASLT tensilelite dir ==="
find ~/src/rocm-libraries-1010lt/projects/hipblaslt -maxdepth 3 -iname '*tensile*' | head -n 100
echo "=== HIPBLASLT library dir ==="
ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/
ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/ 2>/dev/null | head
echo "=== tuning / benchmark entry points (hipblaslt) ==="
find ~/src/rocm-libraries-1010lt/projects/hipblaslt -type d \( -iname '*tuning*' -o -iname '*benchmark*' -o -name 'bin' \) | head -n 60
find ~/src/rocm-libraries-1010lt/projects/hipblaslt -type f \( -iname '*tuning*' -o -iname '*TensileCreate*' -o -iname '*Benchmark*' \) | head -n 120
echo "=== docs mentioning tuning/logic ==="
find ~/src/rocm-libraries-1010lt/projects/hipblaslt -maxdepth 2 -iname '*.md' | head -n 60
echo "=== ROCBLAS gfx1010 install library ==="
ls ~/rocblas-gfx1010-install/lib/rocblas/library/ 2>/dev/null | head -n 40
echo "=== ROCBLAS source logic dirs ==="
find ~/src/rocm-libraries/projects/rocblas -maxdepth 6 -type d -name 'asm_full' 2>/dev/null
find ~/src/rocm-libraries-1010lt/projects/rocblas -maxdepth 6 -type d -name 'asm_full' 2>/dev/null
ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/ 2>/dev/null
} > "$OUT/structure.txt" 2>&1
echo "HB structure done"
wc -l "$OUT/structure.txt"
cat "$OUT/structure.txt"
echo "HB end $(date -Is)"
