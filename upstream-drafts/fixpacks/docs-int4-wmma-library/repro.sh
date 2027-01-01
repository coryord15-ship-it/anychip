#!/bin/sh
# DRAFT - NOT POSTED
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
grep -q "TOPS" "$HERE/docs-patch.md"
grep -q "36.295 TOPS" "$HERE/docs-patch.md"
grep -q "DRAFT - NOT POSTED" "$HERE/docs-patch.md"
echo "PASS docs patch cites repo figures and stays a draft"
