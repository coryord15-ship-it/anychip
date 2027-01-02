#!/bin/bash
# remove.sh - undo the hipBLASLt kernel-pick override.
#
# The override is only an environment variable, so removal is just
# unsetting it (plus deleting the optional profile snippet). The side copy
# stays on disk, untouched, so the override can be re-applied later.
# Stock /opt/rocm files were never modified, so there is nothing to restore.
#
# Usage:
#   ./remove.sh [--dry-run] [--profile]   # --profile also removes
#                                            # ~/.config/hipblaslt-override/env.sh
set -u
DRY=0; PROFILE=0
for a in "$@"; do case "$a" in --dry-run) DRY=1;; --profile) PROFILE=1;; *) echo "unknown arg: $a" >&2; exit 1;; esac; done

STOCK_DIR="/opt/rocm/lib/hipblaslt/library"
BASELINE="$HOME/hipblaslt-override/stock-checksums.sha256"
SNIPPET="$HOME/.config/hipblaslt-override/env.sh"

echo "== hipBLASLt kernel-pick override: remove $([ $DRY = 1 ] && echo '(dry run)') =="
if [ -f "$BASELINE" ] && [ -d "$STOCK_DIR" ]; then
  (cd "$STOCK_DIR" && sha256sum -c "$BASELINE" --quiet) \
    && echo "  stock checksums match baseline -- stock untouched" \
    || echo "  WARNING: stock checksums do NOT match baseline (stock changed since apply -- investigate before trusting stock)"
else
  echo "  note: no stock baseline to check against (nothing to verify)"
fi
echo "  remove = unset HIPBLASLT_TENSILE_LIBPATH"
if [ $DRY = 1 ]; then
  echo "DRY RUN: nothing changed."
  [ $PROFILE = 1 ] && echo "  dry run: profile snippet $SNIPPET would be removed (exists: $([ -f "$SNIPPET" ] && echo yes || echo no))"
  exit 0
fi
unset HIPBLASLT_TENSILE_LIBPATH
if [ $PROFILE = 1 ] && [ -f "$SNIPPET" ]; then
  rm -f "$SNIPPET"
  echo "  profile snippet removed: $SNIPPET"
fi
echo "REMOVED. hipBLASLt is back on stock tables (this shell)."
echo "Side copy kept at ~/hipblaslt-override/library -- re-apply with ./apply.sh"
