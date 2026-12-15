#!/usr/bin/env bash
# qtip-vulkan-launch.sh — Q-tip on the Vulkan lane (llama.cpp ggml-vulkan / Mesa RADV)
#
# Cory's order (Dec 14, 2026, 6:49 PM): "when we run Vulkan, have it load
# our preferences." This script is the HIP champion config translated to
# the Vulkan backend, preference for preference. The full mapping table —
# what maps 1:1, what does not exist on RADV, and the fallback where a
# preference cannot map — is in record-vulkan-qtip-profile.md beside this
# script. Short version of the honest parts:
#
#   * TENSILE_AUTO_GSU_ALGO=1 is NOT set here. It guards a hipBLASLt
#     Tensile reduction bug on the HIP stack; the Vulkan path never loads
#     hipBLASLt or Tensile, so there is nothing for it to guard.
#   * The hipBLASLt override pick tables (~/hipblaslt-override) are NOT
#     applied. They are hipBLASLt solution indices; ggml-vulkan compiles
#     its own shaders. The Dec 14 comparison measured the consequence:
#     Vulkan matched or beat HIP on every measured cell anyway.
#   * RADV on this box exposes bf16: 0 and int dot: 0 on both cards.
#     This config needs neither (weights Q4_K_M, KV cache q8_0). A future
#     bf16-KV preference would NOT map — the fallback is q8_0/f16 KV.
#
# First load of a model on this lane pays a one-time shader-compile
# warm-up (~13 s for the 0.5B, ~78 s wall for the 3B in the Dec 14
# comparison; the 35B's warm-up is unmeasured). It is a cold-start tax,
# not a rate tax, and a server left up pays it once.
#
# Overrides (defaults are the profile; overrides exist for testing):
#   QTIP_MODEL        model file (first shard if split)
#   QTIP_VK_DEVICE    ggml-vulkan device index (0 = RX 9070 XT here)
#   QTIP_VK_NAME      expected card name for the pre-launch assert
#   QTIP_HOST/QTIP_PORT   bind (default loopback 127.0.0.1:8080)
#   QTIP_LLAMA_DIR    llama.cpp Vulkan build dir
set -euo pipefail

LLAMA_DIR="${QTIP_LLAMA_DIR:-$HOME/src/llama.cpp/build-vulkan}"
MODEL="${QTIP_MODEL:-$HOME/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
DEVICE="${QTIP_VK_DEVICE:-0}"
EXPECT_NAME="${QTIP_VK_NAME:-RX 9070 XT}"
HOST="${QTIP_HOST:-127.0.0.1}"
PORT="${QTIP_PORT:-8080}"

SERVER="$LLAMA_DIR/bin/llama-server"
BENCH="$LLAMA_DIR/bin/llama-bench"
[ -x "$SERVER" ] || { echo "FAIL: no llama-server at $SERVER" >&2; exit 1; }
[ -f "$MODEL" ]   || { echo "FAIL: no model at $MODEL" >&2; exit 1; }

# Name-assert BEFORE loading anything: with the device pin set, the
# backend must report exactly the card this profile means. (Mechanism
# proven in the Dec 14 Vulkan comparison recon: with the pin set to the
# 5700, the backend reported "Found 1 Vulkan devices: 0 = AMD Radeon
# RX 5700 XT".)
LISTING="$(GGML_VK_VISIBLE_DEVICES="$DEVICE" "$BENCH" --list-devices 2>&1 || true)"
echo "$LISTING" | grep -q "$EXPECT_NAME" || {
  echo "FAIL: device $DEVICE is not '$EXPECT_NAME'. Backend listing:" >&2
  echo "$LISTING" >&2
  exit 1
}
echo "device assert OK: index $DEVICE = $EXPECT_NAME"

export GGML_VK_VISIBLE_DEVICES="$DEVICE"
export HF_HUB_OFFLINE=1
# Deliberately NOT exported (HIP-stack only, see header):
#   TENSILE_AUTO_GSU_ALGO, HIPBLASLT_TENSILE_LIBPATH, HIP_VISIBLE_DEVICES

# Champion preferences, translated. Threads stay at the llama.cpp
# default — the champion config pins no -t either (bench reported the
# default 12); pinning one here would be a NEW preference, not a copy.
exec "$SERVER" \
  -m "$MODEL" \
  -ngl 99 \
  --n-cpu-moe 20 \
  -c 131072 \
  -ctk q8_0 -ctv q8_0 \
  --host "$HOST" --port "$PORT"
