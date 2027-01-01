#!/bin/sh
# DRAFT - NOT POSTED
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
grep -q "DRAFT - NOT POSTED" "$HERE/README.md"
echo "PASS F-18669-fp16tt2048 draft pack; nothing posted"
