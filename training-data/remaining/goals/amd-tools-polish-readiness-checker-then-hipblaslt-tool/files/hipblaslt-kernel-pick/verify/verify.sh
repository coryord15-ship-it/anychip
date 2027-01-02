#!/bin/bash
# verify.sh - re-bench the 14 fixed shapes + control, stock vs override.
#
# READY TO RUN, NOT RUN YET. Do not run while Q-tip is live on the box --
# it benches the GPU. Run only with Cory's word, after Q-tip is down.
#
# What it does: for each shape in expected.json, runs the single-shape
# proof tool twice (stock env, then HIPBLASLT_TENSILE_LIBPATH pointed at
# the side copy) and checks:
#   pick: override default pick id == expected winner id (exact -- the
#         Dec 11 final-gate criterion)
#   speed: override warm TF >= stock TF at every fixed shape
#          (128@2048 is a pick-only gate; its warm speed is a wash)
#   control: 2048@4096 picks 9e4f0100... at ~157 TF both ways
#
# Proof-tool interface assumed here (from the Dec 11 proof1201 tool):
#   proof-tool M N K   -- prints a line with "defaultId=<32 hex chars>"
#   and a TF figure on its timing line. If the tool on the box prints
#   differently, run ./verify.sh --probe 1024 2048 2048 first: it dumps
#   one shape's raw output so the two grep patterns below can be matched
#   to reality before a full run. Do NOT edit expected numbers to fit a
#   new run -- expected.json is the Dec 11 record; a mismatch is a FAIL
#   to investigate, not a number to update.
#
# Usage:
#   ./verify.sh [--proof-tool PATH] [--probe M N K]
#   (proof tool default: first match of ~/proof1201* ~/hipblaslt-*/proof1201*)
set -u
TOOL=""
PROBE=""
while [ $# -gt 0 ]; do case "$1" in
  --proof-tool) TOOL="$2"; shift 2;;
  --probe) PROBE="$2 $3 $4"; shift 4;;
  *) echo "unknown arg: $1" >&2; exit 1;;
esac; done

cd "$(dirname "$0")/.." || exit 1
[ -n "$TOOL" ] || TOOL=$(ls ~/proof1201* ~/hipblaslt-*/proof1201* 2>/dev/null | head -1)
[ -n "$TOOL" ] && [ -x "$TOOL" ] || { echo "FAIL: no usable proof tool found (tried --proof-tool, ~/proof1201*, ~/hipblaslt-*/proof1201*)" >&2; exit 1; }
echo "proof tool: $TOOL"
SIDE="$HOME/hipblaslt-override/library"
[ -d "$SIDE" ] || { echo "FAIL: side copy missing: $SIDE" >&2; exit 1; }

# One shape, one env. Prints: "<id> <tf>" (tf = last TF figure seen).
run_one() { # $1=M $2=N $3=K $4=env( stock | override )
  local out id tf
  if [ "$4" = override ]; then out=$(HIPBLASLT_TENSILE_LIBPATH="$SIDE" "$TOOL" "$1" "$2" "$3" 2>&1);
  else out=$(env -u HIPBLASLT_TENSILE_LIBPATH "$TOOL" "$1" "$2" "$3" 2>&1); fi
  id=$(echo "$out" | grep -oiE 'defaultId=[0-9a-f]+' | head -1 | cut -d= -f2)
  tf=$(echo "$out" | grep -oE 'defaultTF=[0-9.]+' | tail -1 | cut -d= -f2)
  [ -n "$tf" ] || tf=$(echo "$out" | grep -oE '[0-9]+\.[0-9]+ TF' | tail -1 | awk '{print $1}')
  echo "${id:-NONE} ${tf:-NONE}"
  [ -n "$PROBE" ] && { echo "--- raw output ($4) ---"; echo "$out"; }
}

if [ -n "$PROBE" ]; then
  set -- $PROBE
  echo "PROBE M=$1 N=$2 K=$3 (stock):"; run_one "$1" "$2" "$3" stock
  echo "PROBE M=$1 N=$2 K=$3 (override):"; run_one "$1" "$2" "$3" override
  echo "Check the two grep patterns in this script against the raw output above."
  exit 0
fi

python3 - "$TOOL" <<'PYEOF'
import json, subprocess, sys, os
exp = json.load(open("verify/expected.json"))
tool = sys.argv[1]
side = os.path.expanduser("~/hipblaslt-override/library")
def run(m, n, k, override):
    env = dict(os.environ)
    if override: env["HIPBLASLT_TENSILE_LIBPATH"] = side
    else: env.pop("HIPBLASLT_TENSILE_LIBPATH", None)
    p = subprocess.run([tool, str(m), str(n), str(k)], capture_output=True, text=True, env=env, timeout=300)
    out = p.stdout + p.stderr
    import re
    m_id = re.search(r"defaultId=([0-9a-fA-F]+)", out, re.I)
    tfs = re.findall(r"defaultTF=([0-9]+\.[0-9]+)", out) or re.findall(r"([0-9]+\.[0-9]+) TF", out)
    return (m_id.group(1).lower() if m_id else None, float(tfs[-1]) if tfs else None, out)
fails = 0
for s in exp["shapes"] + [exp["control"]]:
    m, n, k = s["M"], s["N"], s["K"]
    sid, stf, _ = run(m, n, k, False)
    oid, otf, _ = run(m, n, k, True)
    want = s["winner_id_prefix"]
    pick_ok = oid is not None and oid.startswith(want)
    is_control = s is exp["control"]
    if is_control:
        tf_ok = (stf is not None and otf is not None and abs(stf - 157.0) / 157.0 <= 0.05 and abs(otf - 157.0) / 157.0 <= 0.05)
        line = f"M={m} N={n} K={k} CONTROL stock {sid} {stf} TF | override {oid} {otf} TF"
    else:
        tf_ok = otf is not None and otf >= s["stock_tf"]
        if s["M"] == 128 and s["N"] == 2048:
            tf_ok = True  # pick-only gate, documented wash
        line = f"M={m} N={n} K={k} stock {stf} TF | override {oid} {otf} TF (want {want}..., floor {s['stock_tf']} TF)"
    ok = pick_ok and tf_ok
    if not ok: fails += 1
    print(("PASS " if ok else "FAIL ") + line)
print(f"VERIFY: {'PASS' if fails == 0 else f'FAIL ({fails} shape(s) off)'} -- {len(exp['shapes'])+1} shapes, stock vs override")
sys.exit(0 if fails == 0 else 1)
PYEOF
