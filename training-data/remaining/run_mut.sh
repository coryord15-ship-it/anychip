#!/bin/bash
MUT=~/workspace/mut_m6_w3_fnd006/cloud-output
REAL=~/workspace/shadowbringer/cloud-output
BUILD=~/workspace/mut-build-fnd006
export TMPDIR=~/workspace/tmp
mkdir -p $TMPDIR
name="$1"; file="$2"; testbin="$3"; old="$4"; new="$5"; marker="$6"
cp "$REAL/$file" "$MUT/$file" || { echo "$name: COPY-FAIL"; exit 1; }
python3 - "$MUT/$file" "$old" "$new" << 'PYEOF'
import sys
p, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read()
assert old in s, "pattern not found: " + old[:60]
s = s.replace(old, new, 1)
open(p, "w").write(s)
PYEOF
[ $? -ne 0 ] && { echo "$name: APPLY-FAIL"; cp "$REAL/$file" "$MUT/$file"; exit 1; }
grep -q "$marker" "$MUT/$file" || { echo "$name: MARKER-MISSING"; cp "$REAL/$file" "$MUT/$file"; exit 1; }
if ! cmake --build $BUILD --target jobs_test hotreload_test -j$(nproc) > /dev/null 2>&1; then
  echo "$name: BUILD-FAIL"; cp "$REAL/$file" "$MUT/$file"; exit 1
fi
(cd $BUILD && ./$testbin > /dev/null 2>&1)
if [ $? -eq 0 ]; then echo "$name: SURVIVED"; else echo "$name: KILLED"; fi
cp "$REAL/$file" "$MUT/$file"
