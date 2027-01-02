#!/bin/bash
# Full-send upload: 11 packages + 11 JOB files, in queue order.
set -u
LOG=~/workspace/full-send-upload.log
: > "$LOG"
upload_pkg () {
  local local_dir="$1" remote_base="$2"
  ( cd "$local_dir" && find . -type f ! -path "*/__pycache__/*" | sort ) | while read -r f; do
    rel="${f#./}"
    dropbox create-file --path "$remote_base/$rel" --input "$local_dir/$rel" >>"$LOG" 2>&1 \
      && echo "OK  $remote_base/$rel" >>"$LOG" || echo "FAIL $remote_base/$rel" >>"$LOG"
  done
}
PKGS=(trellis-batch-buildings-a-20261029 trellis-batch-buildings-b-20261029 \
      trellis-batch-props-a-20261029 trellis-batch-props-b-20261029 \
      trellis-batch-props-c-20261029 trellis-batch-props-d-20261029 \
      trellis-batch-weapons-20261029 trellis-batch-armor-a-20261029 \
      trellis-batch-armor-b-20261029 trellis-batch-robes-20261029 \
      trellis-creature-shroomroot-20261029)
JOBS=(112 113 114 115 116 117 118 119 120 121 146)
for i in "${!PKGS[@]}"; do
  p="${PKGS[$i]}"; n="${JOBS[$i]}"
  upload_pkg ~/workspace/"$p" "/Shadowpixel/pc-worker/packages/$p"
  dropbox create-file --path "/Shadowpixel/pc-worker/in/JOB-$n.json" --input ~/workspace/"$p"/JOB-"$n".json >>"$LOG" 2>&1 \
    && echo "OK  /Shadowpixel/pc-worker/in/JOB-$n.json" >>"$LOG" || echo "FAIL JOB-$n post" >>"$LOG"
  echo "POSTED job $n ($p)" >>"$LOG"
done
echo "UPLOAD-COMPLETE" >>"$LOG"
