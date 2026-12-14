#!/bin/bash
echo "heartbeat: locate start $(date +%T)"
echo "=== HOME top-level dirs (recent) ==="
ls -lt ~ | head -40
echo "=== stage10-ish dirs anywhere in home ==="
find ~ -maxdepth 3 -type d \( -iname '*stage10*' -o -iname '*stage-10*' -o -iname '*proof5*' \) 2>/dev/null
echo "=== files mentioning proof5 (names) ==="
find ~ -maxdepth 4 -iname '*proof5*' 2>/dev/null | head -50
echo "=== recent .s / disassembly / dump files in home (last 2 days, by mtime) ==="
find ~ -maxdepth 4 -type f \( -iname '*.s' -o -iname '*disasm*' -o -iname '*dump*' -o -iname '*objdump*' \) -mtime -2 2>/dev/null | head -80
echo "=== stage9-proof tree (2 levels) ==="
find ~/stage9-proof -maxdepth 3 2>/dev/null | head -80
echo "heartbeat: locate done $(date +%T)"
