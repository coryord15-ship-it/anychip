#!/bin/bash
LOG=~/workspace/model-cards-upload-log.txt
FID="1_ndlxsJd0yjASbS1UZJ3rDOUWkxcHnGk"
echo "folder id: $FID" > "$LOG"
echo "started: $(date)" >> "$LOG"
ok=0; fail=0
for f in ~/workspace/your_files/model-cards/*.md; do
  name=$(basename "$f")
  if /opt/hatch/bin/hatch_gws_cli drive files create --json "{\"name\":\"$name\",\"parents\":[\"$FID\"],\"mimeType\":\"text/markdown\"}" --upload "$f" --format json > /dev/null 2>&1; then
    ok=$((ok+1)); echo "OK $name" >> "$LOG"
  else
    fail=$((fail+1)); echo "FAIL $name" >> "$LOG"
  fi
done
echo "DONE ok=$ok fail=$fail finished: $(date)" >> "$LOG"
