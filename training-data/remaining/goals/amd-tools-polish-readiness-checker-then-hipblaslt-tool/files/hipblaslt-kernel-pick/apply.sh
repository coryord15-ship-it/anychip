#!/bin/bash
# apply.sh - point hipBLASLt at the corrected side-copy tables.
#
# Mechanism: HIPBLASLT_TENSILE_LIBPATH is the documented, sanctioned
# workflow (AMD's own source: projects/hipblaslt/library/src/amd_detail/
# rocblaslt/src/include/rocblaslt_secure_env.hpp, consumed in
# tensile_host.cpp ~line 3424). The library loads its .co/.dat solution
# libraries from that directory instead of /opt/rocm/lib/hipblaslt/library.
# No stock file is modified. Uninstall is just unsetting the variable
# (see remove.sh).
#
# Usage:
#   ./apply.sh [--dry-run] [--profile]     # --profile also writes the
#                                            # export into ~/.config/hipblaslt-override/env.sh
# Pre-flight (runs in --dry-run too, and refuses to proceed on failure):
#   1. stock dir /opt/rocm/lib/hipblaslt/library exists
#   2. side copy ~/hipblaslt-override/library exists with the two corrected
#      .dat files present
#   3. stock checksums match the recorded baseline (proves stock untouched)
#      -- baseline file: ~/hipblaslt-override/stock-checksums.sha256
#      (created by the first real apply; --dry-run reports it missing
#      instead of failing when no baseline exists yet)
set -u
DRY=0; PROFILE=0
for a in "$@"; do case "$a" in --dry-run) DRY=1;; --profile) PROFILE=1;; *) echo "unknown arg: $a" >&2; exit 1;; esac; done

STOCK_DIR="/opt/rocm/lib/hipblaslt/library"
SIDE_DIR="$HOME/hipblaslt-override/library"
BASELINE="$HOME/hipblaslt-override/stock-checksums.sha256"
DAT1="TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"
DAT2="TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"

fail() { echo "PRE-FLIGHT FAIL: $1" >&2; exit 1; }

echo "== hipBLASLt kernel-pick override: apply $([ $DRY = 1 ] && echo '(dry run)') =="
[ -d "$STOCK_DIR" ] || fail "stock dir missing: $STOCK_DIR"
echo "  stock dir present: $STOCK_DIR"
[ -d "$SIDE_DIR" ] || fail "side copy missing: $SIDE_DIR (run the bypass package install.sh first)"
[ -f "$SIDE_DIR/$DAT1" ] || fail "corrected file missing in side copy: $DAT1"
[ -f "$SIDE_DIR/$DAT2" ] || fail "corrected file missing in side copy: $DAT2"
echo "  side copy present with both corrected .dat files"
if [ -f "$BASELINE" ]; then
  (cd "$STOCK_DIR" && sha256sum -c "$BASELINE" --quiet) || fail "stock checksums DO NOT match baseline -- stock files changed, refusing"
  echo "  stock checksums match baseline -- stock untouched"
else
  echo "  note: no stock baseline at $BASELINE yet"
  if [ $DRY = 0 ]; then
    (cd "$STOCK_DIR" && sha256sum TensileLibrary_*_gfx1201.dat TensileLibrary_*_gfx1201.co 2>/dev/null > "$BASELINE") \
      || fail "could not write stock baseline"
    echo "  stock baseline recorded at $BASELINE"
  else
    echo "  dry run: baseline would be recorded on a real apply"
  fi
fi
echo "  apply = export HIPBLASLT_TENSILE_LIBPATH=$SIDE_DIR"
if [ $DRY = 1 ]; then
  echo "DRY RUN: nothing changed; stock files untouched, no variable set."
  exit 0
fi
export HIPBLASLT_TENSILE_LIBPATH="$SIDE_DIR"
echo "HIPBLASLT_TENSILE_LIBPATH=$HIPBLASLT_TENSILE_LIBPATH"
if [ $PROFILE = 1 ]; then
  mkdir -p "$HOME/.config/hipblaslt-override"
  printf 'export HIPBLASLT_TENSILE_LIBPATH=%s\n' "$SIDE_DIR" > "$HOME/.config/hipblaslt-override/env.sh"
  echo "  profile snippet written: ~/.config/hipblaslt-override/env.sh"
  echo "  (source it from your shell profile to make the override stick)"
fi
echo "APPLIED. Verify with: python3 kernel_pick.py --shape 1024,2048,2048"
echo "Remove with: ./remove.sh"
