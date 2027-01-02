#!/bin/bash
# M5-PERS-004 20x repeat ladder. Logs to ~/workspace (wipe-safe).
# Cleans /tmp before each run and verifies free space (a full /tmp causes
# ENOSPC failures unrelated to the code under test).
BIN=~/workspace/shadowbringer/cloud-output/build-m5b3-w1/persistence_pitr_drill_test
LOG=~/workspace/m5b3-w1-pers004-repeats.log
: > "$LOG"
echo "repeat ladder started $(date -u)" >> "$LOG"
pass=0
for i in $(seq 1 20); do
    rm -rf /tmp/sb_pers004_* 2>/dev/null
    free_kb=$(df -k /tmp | tail -1 | awk '{print $4}')
    if [ "$free_kb" -lt 400000 ]; then
        echo "run $i: SKIPPED (only ${free_kb}KB free on /tmp)" >> "$LOG"
        continue
    fi
    out=$("$BIN" 2>&1 | tail -1)
    echo "run $i: $out (/tmp free ${free_kb}KB)" >> "$LOG"
    if echo "$out" | grep -q "22 passed, 0 failed"; then
        pass=$((pass + 1))
    else
        echo "RUN $i FAILED: $out" >> "$LOG"
    fi
    rm -rf /tmp/sb_pers004_* 2>/dev/null
done
echo "repeat ladder done: $pass/20 clean at $(date -u)" >> "$LOG"
echo "DONE $pass/20"
