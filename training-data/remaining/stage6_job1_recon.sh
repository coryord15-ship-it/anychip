#!/bin/bash
# stage6 job1 recon — read-only
set +e
echo "HEARTBEAT start $(date)"
pkill -f '[l]lama-server' 2>/dev/null; pkill -f '[g]gml-rpc-server' 2>/dev/null; pkill -f '[l]lama-bench' 2>/dev/null; pkill -f '[l]lama-cli' 2>/dev/null
echo "--- seed dirs ---"
ls -la ~/stage5-fp16-seed/ ~/stage4-fp16-seed/ 2>&1
echo "--- stage5 emit log head ---"
head -n 40 ~/stage5_emit.log 2>&1
echo "--- grep create-library cmd in home scripts ---"
grep -rl "create_library\|create-library\|TensileCreateLibrary\|tensilelite" ~/stage5* ~/stage4/ 2>/dev/null | head -20
echo "--- ls home stage dirs ---"
ls -d ~/stage* 2>/dev/null
echo "--- worktree logic dir ---"
find ~/src/rocm-libraries-1010lt/projects/hipblaslt -type d -name gfx1010 2>/dev/null
find ~/src/rocm-libraries-1010lt/projects/hipblaslt -path '*asm_full/gfx1010*' -type f 2>/dev/null
echo "--- build tree python command ---"
grep -rn "_python_command\|Python3_EXECUTABLE\|CMAKE_PREFIX_PATH" ~/hipblaslt-1010-build/CMakeCache.txt 2>/dev/null | head
ls ~/hipblaslt-1010-build | head -30
echo "HEARTBEAT done $(date)"
