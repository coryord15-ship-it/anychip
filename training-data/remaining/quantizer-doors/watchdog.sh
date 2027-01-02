#!/bin/bash
# Watchdog for the Door 3 build driver: the VM runtime has restarted twice
# (Dec 27 ~19:52 and ~21:46 UTC), each time killing the VM-side driver
# while the PC-side shard job kept running. Everything the driver does is
# manifest-resumable, so relaunching it is always safe. This loop checks
# every 10 min: if no build-driver.py is alive and no terminal marker
# (BUILD_COMPLETE / BUILD_STUCK / BUILD_ASSEMBLE_FAILED) exists in any
# driver log, relaunch the driver exactly as designed.
cd ~/workspace/quantizer-doors || exit 1
while true; do
  if grep -h -q -E 'BUILD_COMPLETE|BUILD_STUCK|BUILD_ASSEMBLE_FAILED' build-driver*.log 2>/dev/null; then
    echo "[$(date)] terminal marker found - watchdog exiting" >> watchdog.log
    exit 0
  fi
  if ! pgrep -f 'build-driver.py 24' > /dev/null; then
    echo "[$(date)] driver not running - relaunching" >> watchdog.log
    nohup python3 build-driver.py 24 >> build-driver-watchdog.log 2>&1 &
  fi
  sleep 600
done
